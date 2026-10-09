from __future__ import annotations

import time
import socket
import threading
import random
import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from src.utils import clip


@dataclass
class AttackCfg:
    enable: bool
    dst_ip: str
    dst_port: int

    # 兼容：ue_src_ips 为空则回退到 src_ip
    src_ip: str = "10.45.0.10"
    ue_src_ips: List[str] = field(default_factory=list)

    # 两阶段
    mode: str = "two_stage"          # two_stage | flood_only
    stage1_steps: int = 200
    scan_ports: List[int] = field(default_factory=lambda: [22, 23, 80, 443, 9000])
    scan_pps: int = 2

    flood_pps_per_bot_min: int = 5
    flood_pps_per_bot_max: int = 60
    # Optional flood-only mixed target port for business-path coupling tests.
    # Default keeps legacy behavior: 100% packets go to dst_port.
    flood_mix_dst_port: Optional[int] = None
    flood_mix_ratio: float = 0.0

    max_bots: int = 30
    payload_prefix: str = "ATTACK"
    tick_sec: float = 0.2

    # 可选：威胁缓解/回收段（攻击强度线性下降）
    # k < ramp_down_start_step           : factor=1
    # ramp_down_start_step..+steps      : factor 从 1 线性降到 0
    # k >= ramp_down_start_step+steps   : factor=0
    ramp_down_start_step: int = 600
    ramp_down_steps: int = 120

    external_inject: bool = True


def _ip_to_dev_map() -> Dict[str, str]:
    try:
        p = subprocess.run(
            ["bash", "-lc", "ip -o -4 addr show | awk '{print $2,$4}'"],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return {}
        m: Dict[str, str] = {}
        for ln in (p.stdout or "").splitlines():
            parts = ln.strip().split()
            if len(parts) != 2:
                continue
            dev, cidr = parts
            ip = cidr.split("/")[0]
            if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip):
                m[ip] = dev
        return m
    except Exception:
        return {}


def _set_bind_to_device(sock: socket.socket, dev: str) -> bool:
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, dev.encode())
        return True
    except Exception:
        return False


def _try_enable_freebind(sock: socket.socket) -> None:
    try:
        IP_FREEBIND = 15
        sock.setsockopt(socket.SOL_IP, IP_FREEBIND, 1)
    except Exception:
        pass


class AttackGenerator:
    def __init__(self, cfg: AttackCfg, seed: int = 0):
        self.cfg = cfg
        self.rng = random.Random(seed)

        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

        self._k = 0
        self._delta = 0.0
        self._bots: List[str] = []
        self.last_pps_total = 0.0

        self._sock_by_ip: Dict[str, socket.socket] = {}
        self._sock_last_refresh = 0.0
        self._redirect_enable = False
        self._redirect_prob = 0.0
        self._redirect_ip = "127.0.0.1"
        self._redirect_port = 19000
        self._redirect_lock = threading.Lock()

    def set_step(self, k: int) -> None:
        self._k = int(k)

    def set_delta(self, delta: float) -> None:
        self._delta = float(clip(delta, 0.0, 1.0))

    def update_bots(self, infected_ue_ips: List[str]) -> None:
        uniq = []
        seen = set()
        for ip in infected_ue_ips or []:
            if ip in seen:
                continue
            seen.add(ip)
            uniq.append(ip)
        self._bots = uniq[: int(self.cfg.max_bots)]

    def set_user_redirect(
        self,
        enable: bool,
        prob: float,
        dst_ip: str = "127.0.0.1",
        dst_port: int = 19000,
    ) -> None:
        with self._redirect_lock:
            self._redirect_enable = bool(enable)
            self._redirect_prob = float(clip(prob, 0.0, 1.0))
            self._redirect_ip = str(dst_ip)
            self._redirect_port = int(dst_port)

    def start(self) -> None:
        if not self.cfg.enable:
            return
        if self._th and self._th.is_alive():
            return
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)
        for s in list(self._sock_by_ip.values()):
            try:
                s.close()
            except Exception:
                pass
        self._sock_by_ip.clear()

    def _pick_src_pool(self) -> List[str]:
        pool = list(self.cfg.ue_src_ips) if self.cfg.ue_src_ips else []
        if not pool:
            pool = [self.cfg.src_ip]
        out = []
        seen = set()
        for ip in pool:
            if ip in seen:
                continue
            seen.add(ip)
            out.append(ip)
        return out

    def _ensure_socket(self, src_ip: str, ip2dev: Dict[str, str]) -> None:
        if src_ip in self._sock_by_ip:
            return

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setblocking(True)
            _try_enable_freebind(s)

            bound = False
            # 1) try binding to the requested src_ip directly
            if src_ip in ip2dev:
                try:
                    s.bind((src_ip, 0))
                    bound = True
                except Exception:
                    bound = False

            # 2) try SO_BINDTODEVICE fallback
            if not bound:
                dev = ip2dev.get(src_ip)
                if dev and _set_bind_to_device(s, dev):
                    try:
                        s.bind(("0.0.0.0", 0))
                        bound = True
                    except Exception:
                        bound = False

            # 3) src_ip not on this host at all -> unbound socket (kernel picks route src)
            if not bound:
                try:
                    s.bind(("0.0.0.0", 0))
                    bound = True
                    print(f"[ATK-SOCK] src_ip={src_ip} not local, fallback to 0.0.0.0 "
                          f"(kernel will pick route src) sock={s.getsockname()}")
                except Exception:
                    bound = False

            if bound:
                self._sock_by_ip[src_ip] = s
            else:
                try:
                    s.close()
                except Exception:
                    pass
        except Exception:
            return

    def _refresh_sockets(self, force: bool = False) -> None:
        now = time.time()
        if (not force) and (now - self._sock_last_refresh < 1.0):
            return
        self._sock_last_refresh = now

        ip2dev = _ip_to_dev_map()
        for ip in self._pick_src_pool():
            self._ensure_socket(ip, ip2dev)

        dead = []
        for ip, s in self._sock_by_ip.items():
            try:
                s.getsockname()
            except Exception:
                dead.append(ip)
        for ip in dead:
            try:
                self._sock_by_ip[ip].close()
            except Exception:
                pass
            self._sock_by_ip.pop(ip, None)

    def _attack_factor(self, k: int) -> float:
        """Return [0,1] multiplier for attack intensity (mitigation/ramp-down)."""
        start = int(getattr(self.cfg, "ramp_down_start_step", 10**9))
        steps = int(getattr(self.cfg, "ramp_down_steps", 0))
        if steps <= 0 or k < start:
            return 1.0
        if k >= start + steps:
            return 0.0
        # Linear decay in (start, start+steps)
        return float(max(0.0, min(1.0, 1.0 - (k - start) / float(steps))))

    def _run(self) -> None:
        tick = max(0.05, float(self.cfg.tick_sec))
        seq = 0
        _dbg_counter = 0
        _err_count: Dict[str, int] = {}
        _last_err_print = 0.0

        print(f"[ATK] thread started  tick={tick:.2f}s dst={self.cfg.dst_ip}:{self.cfg.dst_port} "
              f"mode={self.cfg.mode} src_ip={self.cfg.src_ip}")

        while not self._stop.is_set():
            self._refresh_sockets()

            if _dbg_counter % 50 == 0:
                print(f"[ATK-SOCK] tick#{_dbg_counter} sockets={list(self._sock_by_ip.keys())}")

            if not self._sock_by_ip:
                if _dbg_counter % 50 == 0:
                    print(f"[ATK] no sockets available (tick#{_dbg_counter})")
                _dbg_counter += 1
                self.last_pps_total = 0.0
                time.sleep(tick)
                continue

            k = self._k
            delta = self._delta

            factor = self._attack_factor(k)
            if factor <= 0.0:
                self.last_pps_total = 0.0
                time.sleep(tick)
                continue

            stage = "flood"
            if self.cfg.mode == "two_stage" and k < int(self.cfg.stage1_steps):
                stage = "silent"

            bots = self._bots
            if not bots:
                bots = self.rng.sample(list(self._sock_by_ip.keys()), k=min(1, len(self._sock_by_ip)))

            total_sent = 0
            total_fail = 0
            total_redirected = 0
            with self._redirect_lock:
                redirect_enable = bool(self._redirect_enable)
                redirect_prob = float(self._redirect_prob)
                redirect_ip = str(self._redirect_ip)
                redirect_port = int(self._redirect_port)

            if stage == "silent":
                per_bot_pps = float(max(0, int(self.cfg.scan_pps))) * factor
                n_each = int(round(per_bot_pps * tick))
                for ip in bots:
                    s = self._sock_by_ip.get(ip)
                    if not s:
                        continue
                    for _ in range(n_each):
                        dport = int(self.rng.choice(self.cfg.scan_ports)) if self.cfg.scan_ports else int(self.cfg.dst_port)
                        dst_ip = self.cfg.dst_ip
                        if redirect_enable and (self.rng.random() < redirect_prob):
                            dst_ip = redirect_ip
                            dport = redirect_port
                            total_redirected += 1
                        payload = f"SCAN|seq={seq}|k={k}|ts={time.time():.3f}".encode()
                        try:
                            s.sendto(payload, (dst_ip, dport))
                            total_sent += 1
                        except Exception as e:
                            total_fail += 1
                            ekey = f"silent|{ip}|{type(e).__name__}"
                            _err_count[ekey] = _err_count.get(ekey, 0) + 1
                            now = time.time()
                            if _err_count[ekey] <= 3 or (now - _last_err_print > 5.0):
                                sockname = "?"
                                try:
                                    sockname = str(s.getsockname())
                                except Exception:
                                    pass
                                print(f"[ATK-ERR] stage=silent src={ip} sock={sockname} "
                                      f"dst={dst_ip}:{dport} err={repr(e)} "
                                      f"(count={_err_count[ekey]})")
                                _last_err_print = now
                        seq += 1
            else:
                per_bot_pps = (self.cfg.flood_pps_per_bot_min + delta * (
                    self.cfg.flood_pps_per_bot_max - self.cfg.flood_pps_per_bot_min
                )) * factor
                per_bot_pps = float(max(0.0, per_bot_pps))
                n_each = int(round(per_bot_pps * tick))
                mix_port = self.cfg.flood_mix_dst_port
                mix_ratio = float(clip(self.cfg.flood_mix_ratio, 0.0, 1.0))
                use_mix = (mix_port is not None) and (mix_ratio > 0.0)
                for ip in bots:
                    s = self._sock_by_ip.get(ip)
                    if not s:
                        continue
                    payload = f"{self.cfg.payload_prefix}|FLOOD|seq={seq}|delta={delta:.3f}|k={k}|ts={time.time():.3f}".encode()
                    for _ in range(n_each):
                        dport = int(self.cfg.dst_port)
                        if use_mix and (self.rng.random() < mix_ratio):
                            dport = int(mix_port)
                        dst_ip = self.cfg.dst_ip
                        if redirect_enable and (self.rng.random() < redirect_prob):
                            dst_ip = redirect_ip
                            dport = redirect_port
                            total_redirected += 1
                        try:
                            s.sendto(payload, (dst_ip, dport))
                            total_sent += 1
                        except Exception as e:
                            total_fail += 1
                            ekey = f"flood|{ip}|{type(e).__name__}"
                            _err_count[ekey] = _err_count.get(ekey, 0) + 1
                            now = time.time()
                            if _err_count[ekey] <= 3 or (now - _last_err_print > 5.0):
                                sockname = "?"
                                try:
                                    sockname = str(s.getsockname())
                                except Exception:
                                    pass
                                print(f"[ATK-ERR] stage=flood src={ip} sock={sockname} "
                                      f"dst={dst_ip}:{dport} err={repr(e)} "
                                      f"(count={_err_count[ekey]})")
                                _last_err_print = now
                        seq += 1

            self.last_pps_total = total_sent / tick if tick > 0 else 0.0
            if _dbg_counter % 50 == 0:
                print(f"[ATK] tick#{_dbg_counter} stage={stage} bots={len(bots)} "
                      f"socks={len(self._sock_by_ip)} sent={total_sent} fail={total_fail} "
                      f"pps={self.last_pps_total:.1f} redir_user={total_redirected} "
                      f"redir_enable={redirect_enable} redir_prob={redirect_prob:.3f}")
            _dbg_counter += 1
            time.sleep(tick)




