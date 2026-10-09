from __future__ import annotations

import time
import socket
import threading
import subprocess
import random
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

import numpy as np


@dataclass
class BenignWorkloadCfg:
    enable: bool = True
    dst_ip: str = "10.45.0.1"
    dst_port: int = 9200
    bind_ip: str = "0.0.0.0"
    mode: str = "udp_rr"
    concurrency: int = 5
    pps_per_client: float = 20.0
    timeout_ms: int = 500
    payload_bytes: int = 800
    token: str = "APP"
    # receiver_mode: external | local | netns
    receiver_mode: str = "external"
    receiver_in_netns: bool = True
    receiver_netns: str = "srv"
    resolve_dst_from_netns: bool = True
    strict_real_path: bool = True
    healthcheck_packets: int = 5
    response_delay_ms: float = 0.0
    response_drop_prob: float = 0.0
    response_drop_extra_prob: float = 0.0
    response_drop_prob_cap: float = 0.02
    response_drop_seed: int = 0


class BenignAppReceiver:
    """
    UDP echo receiver for benign app workload.
    Implementation is intentionally simple and mirrors BizReceiver, but kept separate
    to avoid changing biz_probe semantics.
    """

    def __init__(self, cfg: BenignWorkloadCfg):
        self.cfg = cfg
        self._proc: Optional[subprocess.Popen] = None
        self._th: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.mode = "off"
        self.last_error: str = ""
        self._drop_lock = threading.Lock()
        self._drop_rng = random.Random(int(getattr(cfg, "response_drop_seed", 0)))
        self._request_count = 0
        self._drop_count = 0
        self._drop_prob_sum = 0.0

    def drop_stats(self) -> Dict[str, Any]:
        with self._drop_lock:
            request_count = int(self._request_count)
            drop_count = int(self._drop_count)
            prob_sum = float(self._drop_prob_sum)
        return {
            "request_count": request_count,
            "drop_count": drop_count,
            "drop_ratio": float(drop_count / request_count) if request_count > 0 else 0.0,
            "drop_prob_mean": float(prob_sum / request_count) if request_count > 0 else 0.0,
        }

    def start(self) -> None:
        if not self.cfg.enable:
            return
        mode = str(getattr(self.cfg, "receiver_mode", "external")).strip().lower()
        if mode == "external":
            self.mode = "external"
            print("[APP] receiver_mode=external (use existing service endpoint)")
            return
        if mode == "local":
            self._start_local()
            self.mode = "local"
            return
        if mode == "netns":
            self.cfg.receiver_in_netns = True

        if self.cfg.receiver_in_netns and self.cfg.receiver_netns:
            if self._start_netns():
                self.mode = "netns"
                return
            if self.cfg.strict_real_path:
                self.mode = "off"
                if not self.last_error:
                    self.last_error = "netns receiver start failed"
                print(f"[APP][ERROR] strict_real_path=true and receiver(netns) failed: {self.last_error}")
                return
        self._start_local()
        self.mode = "local"

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    def _start_netns(self) -> bool:
        delay_ms = max(0.0, float(getattr(self.cfg, "response_delay_ms", 0.0)))
        drop_prob = self._current_response_drop_prob()
        drop_seed = int(getattr(self.cfg, "response_drop_seed", 0))
        code = (
            "import time\n"
            "import socket\n"
            "import random\n"
            "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
            "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
            f"s.bind(('{self.cfg.bind_ip}',{int(self.cfg.dst_port)}))\n"
            f"delay={delay_ms / 1000.0:.9f}\n"
            f"drop_prob={drop_prob:.9f}\n"
            f"rng=random.Random({drop_seed})\n"
            "while True:\n"
            "  d,a=s.recvfrom(4096)\n"
            "  if drop_prob>0 and rng.random()<drop_prob:\n"
            "    continue\n"
            "  if delay>0:\n"
            "    time.sleep(delay)\n"
            "  s.sendto(d,a)\n"
        )
        cmd = [
            "ip",
            "netns",
            "exec",
            self.cfg.receiver_netns,
            "python3",
            "-u",
            "-c",
            code,
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(0.15)
            if self._proc.poll() is None:
                print(f"[APP] receiver started in netns={self.cfg.receiver_netns} udp:{self.cfg.dst_port}")
                return True
            stderr_text = ""
            try:
                _, stderr_text = self._proc.communicate(timeout=0.2)
            except Exception:
                pass
            self.last_error = (stderr_text or "").strip() or "subprocess exited immediately"
            return False
        except Exception as e:
            self._proc = None
            self.last_error = repr(e)
            return False

    def _start_local(self) -> None:
        self._stop.clear()
        self._th = threading.Thread(target=self._run_local, daemon=True)
        self._th.start()
        print(f"[APP] receiver started locally on {self.cfg.bind_ip}:{self.cfg.dst_port}")

    def _run_local(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.cfg.bind_ip, int(self.cfg.dst_port)))
        s.settimeout(0.5)
        while not self._stop.is_set():
            try:
                data, addr = s.recvfrom(4096)
                if self._should_drop_response():
                    continue
                delay_ms = max(0.0, float(getattr(self.cfg, "response_delay_ms", 0.0)))
                if delay_ms > 0.0:
                    time.sleep(delay_ms / 1000.0)
                s.sendto(data, addr)
            except socket.timeout:
                continue
            except Exception:
                continue
        s.close()

    def _current_response_drop_prob(self) -> float:
        base = max(0.0, float(getattr(self.cfg, "response_drop_prob", 0.0)))
        extra = max(0.0, float(getattr(self.cfg, "response_drop_extra_prob", 0.0)))
        cap = max(0.0, float(getattr(self.cfg, "response_drop_prob_cap", 0.02)))
        return min(cap, base + extra)

    def _should_drop_response(self) -> bool:
        drop_prob = self._current_response_drop_prob()
        with self._drop_lock:
            self._request_count += 1
            self._drop_prob_sum += drop_prob
            if drop_prob <= 0.0:
                return False
            if self._drop_rng.random() < drop_prob:
                self._drop_count += 1
                return True
        return False


class BenignAppClient:
    """Heavier UDP request-response benign workload with per-step snapshot/reset stats."""

    def __init__(self, cfg: BenignWorkloadCfg):
        self.cfg = cfg
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()

        self._sent_pkts = 0
        self._sent_bytes = 0
        self._ok_pkts = 0
        self._timeout_pkts = 0
        self._rx_bytes = 0
        self._rtts_ms: List[float] = []
        self._step_window_sec: float = 1.0
        self._bucket_base_mono: Optional[float] = None
        self._bucket_next_emit: int = 0
        self._bucket_stats: Dict[int, Dict[str, Any]] = {}
        self.last_error: str = ""
        self.started: bool = False

    def set_step_window(self, window_sec: float) -> None:
        with self._lock:
            self._step_window_sec = max(1e-3, float(window_sec))
            if self._bucket_base_mono is None:
                self._bucket_base_mono = time.monotonic()

    def start(self) -> None:
        if not self.cfg.enable:
            return
        if self.started:
            return
        self._stop.clear()
        n = max(1, int(self.cfg.concurrency))
        for idx in range(n):
            th = threading.Thread(target=self._run_worker, args=(idx,), daemon=True)
            self._threads.append(th)
            th.start()
        self.started = True
        print(
            f"[APP] client started -> {self.cfg.dst_ip}:{self.cfg.dst_port} "
            f"mode={self.cfg.mode} concurrency={n} pps_per_client={self.cfg.pps_per_client:.1f}"
        )

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)
        self._threads = []
        self.started = False

    def healthcheck(self, packets: int = 5) -> Dict[str, Any]:
        n = max(1, int(packets))
        timeout_sec = max(0.05, float(self.cfg.timeout_ms) / 1000.0)
        payload_len = max(32, int(self.cfg.payload_bytes))
        ok = 0
        sent = 0
        timeout = 0
        rtts: List[float] = []
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout_sec)
        try:
            for i in range(n):
                t0 = time.time()
                hdr = f"{self.cfg.token}|health=1|idx={i}|ts={t0:.6f}|".encode()
                pad = b"A" * max(0, payload_len - len(hdr))
                payload = hdr + pad
                try:
                    sock.sendto(payload, (self.cfg.dst_ip, int(self.cfg.dst_port)))
                    sent += 1
                    data, _ = sock.recvfrom(4096)
                    if data.startswith(self.cfg.token.encode()):
                        ok += 1
                    rtts.append((time.time() - t0) * 1000.0)
                except socket.timeout:
                    timeout += 1
                except Exception as e:
                    timeout += 1
                    self.last_error = repr(e)
        finally:
            sock.close()
        return {
            "ok": int(ok),
            "sent": int(sent),
            "timeout": int(timeout),
            "rtt_p50_ms": float(np.percentile(rtts, 50)) if rtts else 0.0,
            "rtt_p95_ms": float(np.percentile(rtts, 95)) if rtts else 0.0,
        }

    def snapshot_and_reset(self, window_sec: float) -> Dict[str, Any]:
        self.set_step_window(window_sec)
        with self._lock:
            sent_pkts = 0
            sent_bytes = 0
            ok_pkts = 0
            timeout_pkts = 0
            rx_bytes = 0
            rtts: List[float] = []
            current_bucket = self._bucket_id_locked(time.monotonic())
            ready_bucket = current_bucket - 2
            emit_bucket = self._bucket_next_emit
            if ready_bucket >= emit_bucket:
                bucket = self._bucket_stats.pop(emit_bucket, None)
                if bucket is not None:
                    sent_pkts = int(bucket.get("sent_pkts", 0))
                    sent_bytes = int(bucket.get("sent_bytes", 0))
                    ok_pkts = int(bucket.get("ok_pkts", 0))
                    timeout_pkts = int(bucket.get("timeout_pkts", 0))
                    rx_bytes = int(bucket.get("rx_bytes", 0))
                    rtts = list(bucket.get("rtts_ms", []))
                self._bucket_next_emit += 1

        success_rate = float(ok_pkts / sent_pkts) if sent_pkts > 0 else 0.0
        delivery_ratio = float(rx_bytes / sent_bytes) if sent_bytes > 0 else 0.0
        success_rate = min(1.0, max(0.0, float(success_rate)))
        delivery_ratio = min(1.0, max(0.0, float(delivery_ratio)))
        goodput_bps = float(rx_bytes / max(1e-6, float(window_sec)))
        rtt_samples = int(len(rtts))
        out: Dict[str, Any] = {
            "m_app_sent_pkts": int(sent_pkts),
            "m_app_sent_bytes": int(sent_bytes),
            "m_app_ok_pkts": int(ok_pkts),
            "m_app_timeout_pkts": int(timeout_pkts),
            "m_app_rx_bytes": int(rx_bytes),
            "m_app_success_rate": float(success_rate),
            "m_app_delivery_ratio": float(delivery_ratio),
            "m_app_goodput_bps": float(goodput_bps),
            "m_app_rtt_samples": int(rtt_samples),
            "m_app_rtt_p50_ms": float(np.percentile(rtts, 50)) if rtts else 0.0,
            "m_app_rtt_p95_ms": float(np.percentile(rtts, 95)) if rtts else 0.0,
        }
        return out

    def _bucket_id_locked(self, t_mono: float) -> int:
        if self._bucket_base_mono is None:
            self._bucket_base_mono = float(t_mono)
        span = max(1e-3, float(self._step_window_sec))
        return int(max(0.0, (float(t_mono) - float(self._bucket_base_mono)) / span))

    def _bucket_locked(self, bucket_id: int) -> Dict[str, Any]:
        b = self._bucket_stats.get(bucket_id)
        if b is None:
            b = {
                "sent_pkts": 0,
                "sent_bytes": 0,
                "ok_pkts": 0,
                "timeout_pkts": 0,
                "rx_bytes": 0,
                "rtts_ms": [],
            }
            self._bucket_stats[bucket_id] = b
        return b

    def _run_worker(self, worker_idx: int) -> None:
        if str(self.cfg.mode).lower() != "udp_rr":
            # MVP: only udp_rr is supported
            return
        pps = max(0.1, float(self.cfg.pps_per_client))
        interval = 1.0 / pps
        timeout_sec = max(0.05, float(self.cfg.timeout_ms) / 1000.0)
        payload_len = max(32, int(self.cfg.payload_bytes))

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout_sec)

        seq = 0
        while not self._stop.is_set():
            t0 = time.time()
            t0_mono = time.monotonic()
            hdr = f"{self.cfg.token}|w={worker_idx}|seq={seq}|ts={t0:.6f}|".encode()
            pad = b"P" * max(0, payload_len - len(hdr))
            payload = hdr + pad
            sent = False
            bucket_id: Optional[int] = None
            try:
                sock.sendto(payload, (self.cfg.dst_ip, int(self.cfg.dst_port)))
                sent = True
            except Exception as e:
                self.last_error = repr(e)

            if sent:
                with self._lock:
                    bucket_id = self._bucket_id_locked(t0_mono)
                    bucket = self._bucket_locked(bucket_id)
                    bucket["sent_pkts"] += 1
                    bucket["sent_bytes"] += len(payload)

                try:
                    data, _ = sock.recvfrom(4096)
                    t1_mono = time.monotonic()
                    with self._lock:
                        bucket = self._bucket_locked(bucket_id if bucket_id is not None else self._bucket_id_locked(t0_mono))
                        bucket["ok_pkts"] += 1
                        bucket["rx_bytes"] += len(data)
                        bucket["rtts_ms"].append((t1_mono - t0_mono) * 1000.0)
                except socket.timeout:
                    with self._lock:
                        bucket = self._bucket_locked(bucket_id if bucket_id is not None else self._bucket_id_locked(t0_mono))
                        bucket["timeout_pkts"] += 1
                except Exception:
                    self.last_error = "recv exception"
                    with self._lock:
                        bucket = self._bucket_locked(bucket_id if bucket_id is not None else self._bucket_id_locked(t0_mono))
                        bucket["timeout_pkts"] += 1

            seq += 1
            now = time.time()
            sleep_for = interval - (now - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

        sock.close()


def resolve_netns_ipv4_for_app(netns: str) -> Optional[str]:
    """
    Pick first non-loopback IPv4 from target netns for benign app workload.
    Implementation mirrors biz_probe.resolve_netns_ipv4 but kept separate to avoid imports coupling.
    """
    if not netns:
        return None
    cmd = f"ip netns exec {netns} ip -o -4 addr show | awk '{{print $2,$4}}'"
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        if p.returncode != 0:
            return None
        for ln in (p.stdout or "").splitlines():
            parts = ln.strip().split()
            if len(parts) != 2:
                continue
            dev, cidr = parts
            ip = cidr.split("/")[0]
            if dev == "lo":
                continue
            if ip.startswith("127."):
                continue
            return ip
        return None
    except Exception:
        return None
