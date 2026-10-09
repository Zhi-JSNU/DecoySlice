from __future__ import annotations

import os
import time
import socket
import threading
import subprocess
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

import numpy as np


@dataclass
class BizProbeCfg:
    enable: bool = True
    dst_ip: str = "172.19.0.2"
    dst_port: int = 9100
    bind_ip: str = "0.0.0.0"
    interval_sec: float = 0.2
    timeout_ms: int = 300
    payload_bytes: int = 200
    token: str = "BIZ"
    # receiver_mode: external | local | netns
    receiver_mode: str = "external"
    receiver_in_netns: bool = True
    receiver_netns: str = "srv"
    resolve_dst_from_netns: bool = True
    strict_real_path: bool = True
    healthcheck_packets: int = 3
    response_delay_ms: float = 0.0


class BizReceiver:
    """
    Lightweight UDP echo receiver for benign probe traffic.
    Preferred path: run inside target netns (srv) via subprocess.
    Fallback path: local thread on host namespace.
    """

    def __init__(self, cfg: BizProbeCfg):
        self.cfg = cfg
        self._proc: Optional[subprocess.Popen] = None
        self._th: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.mode = "off"
        self.last_error: str = ""

    def start(self) -> None:
        if not self.cfg.enable:
            return
        mode = str(getattr(self.cfg, "receiver_mode", "external")).strip().lower()
        if mode == "external":
            self.mode = "external"
            print("[BIZ] receiver_mode=external (use existing service endpoint)")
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
                print(f"[BIZ][ERROR] strict_real_path=true and receiver(netns) failed: {self.last_error}")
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
        code = (
            "import time\n"
            "import socket\n"
            "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
            "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
            f"s.bind(('{self.cfg.bind_ip}',{int(self.cfg.dst_port)}))\n"
            f"delay={delay_ms / 1000.0:.9f}\n"
            "while True:\n"
            "  d,a=s.recvfrom(4096)\n"
            "  if delay>0:\n"
            "    time.sleep(delay)\n"
            "  s.sendto(d,a)\n"
        )
        cmd = [
            "ip", "netns", "exec", self.cfg.receiver_netns,
            "python3", "-u", "-c", code,
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(0.15)
            if self._proc.poll() is None:
                print(f"[BIZ] receiver started in netns={self.cfg.receiver_netns} udp:{self.cfg.dst_port}")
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
        print(f"[BIZ] receiver started locally on {self.cfg.bind_ip}:{self.cfg.dst_port}")

    def _run_local(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.cfg.bind_ip, int(self.cfg.dst_port)))
        s.settimeout(0.5)
        while not self._stop.is_set():
            try:
                data, addr = s.recvfrom(4096)
                delay_ms = max(0.0, float(getattr(self.cfg, "response_delay_ms", 0.0)))
                if delay_ms > 0.0:
                    time.sleep(delay_ms / 1000.0)
                s.sendto(data, addr)
            except socket.timeout:
                continue
            except Exception:
                continue
        s.close()


class BizSender:
    """Lightweight UDP sender/RTT probe with per-step snapshot/reset stats."""

    def __init__(self, cfg: BizProbeCfg):
        self.cfg = cfg
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._seq = 0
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
        self._recent_rtts_ms: List[float] = []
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
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        self.started = True
        print(f"[BIZ] sender started -> {self.cfg.dst_ip}:{self.cfg.dst_port} interval={self.cfg.interval_sec:.3f}s")

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
        self.started = False

    def healthcheck(self, packets: int = 3) -> Dict[str, Any]:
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
                pad = b"H" * max(0, payload_len - len(hdr))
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
        rtt_p50 = float(np.percentile(rtts, 50)) if rtts else 0.0
        rtt_p95 = float(np.percentile(rtts, 95)) if rtts else 0.0
        if 0 < rtt_samples < 8:
            recent = (self._recent_rtts_ms + rtts)[-32:]
            if recent:
                rtt_p95 = float(np.percentile(recent, 95))
        if rtts:
            self._recent_rtts_ms = (self._recent_rtts_ms + rtts)[-32:]
        out: Dict[str, Any] = {
            "m_biz_sent_pkts": int(sent_pkts),
            "m_biz_sent_bytes": int(sent_bytes),
            "m_biz_ok_pkts": int(ok_pkts),
            "m_biz_timeout_pkts": int(timeout_pkts),
            "m_biz_rx_bytes": int(rx_bytes),
            "m_biz_success_rate": float(success_rate),
            "m_biz_delivery_ratio": float(delivery_ratio),
            "m_biz_goodput_bps": float(goodput_bps),
            "m_biz_rtt_samples": int(rtt_samples),
            # RTT fields are produced on a completed step bucket; if no samples, set 0.
            "m_biz_rtt_p50_ms": float(rtt_p50),
            "m_biz_rtt_p95_ms": float(rtt_p95),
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

    def _run(self) -> None:
        interval = max(0.05, float(self.cfg.interval_sec))
        timeout_sec = max(0.05, float(self.cfg.timeout_ms) / 1000.0)
        payload_len = max(32, int(self.cfg.payload_bytes))
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout_sec)

        while not self._stop.is_set():
            seq = self._seq
            self._seq += 1
            t0 = time.time()
            t0_mono = time.monotonic()
            hdr = f"{self.cfg.token}|seq={seq}|ts={t0:.6f}|".encode()
            pad = b"X" * max(0, payload_len - len(hdr))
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

            now = time.monotonic()
            sleep_for = interval - (now - t0_mono)
            if sleep_for > 0:
                time.sleep(sleep_for)

        sock.close()


def resolve_netns_ipv4(netns: str) -> Optional[str]:
    """
    Pick first non-loopback IPv4 from target netns.
    Selection rule: keep command output order from `ip -o -4 addr show`, skip lo/127.*.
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
