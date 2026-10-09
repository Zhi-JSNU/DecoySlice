# src/real_metrics.py
from __future__ import annotations

import time
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

from src.utils import clip


@dataclass
class RealProbeCfg:
    upf_metrics_url: str
    smf_metrics_url: str
    amf_metrics_url: str

    tun_business: str
    tun_control: str
    tun_honeynet: str

    rate_scale_Bps: float = 5e6
    sample_dt: float = 0.5
    # Optional business-priority iface observation set and aggregation mode.
    # Defaults preserve legacy behavior.
    bw_observe_ifaces: List[str] = field(default_factory=list)
    bw_observe_agg: str = "max"


def _read_url_text(url: str, timeout: float = 1.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _parse_prometheus_gauge(text: str, patterns: List[str]) -> Optional[float]:
    if not text:
        return None
    for pat in patterns:
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    return None


def _iface_bytes(iface: str) -> Tuple[int, int]:
    base = f"/sys/class/net/{iface}/statistics"
    try:
        rx = int(open(os.path.join(base, "rx_bytes"), "r").read().strip())
        tx = int(open(os.path.join(base, "tx_bytes"), "r").read().strip())
        return rx, tx
    except Exception:
        return 0, 0


def _iface_bytes_ip_link(iface: str) -> Tuple[int, int]:
    """Fallback: parse bytes from `ip -s link show dev <iface>` (works even if /sys is unavailable)."""
    try:
        import subprocess

        p = subprocess.run(
            ["bash", "-lc", f"ip -s link show dev {iface}"],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return 0, 0
        rx, tx = 0, 0
        lines = (p.stdout or "").splitlines()
        for i, ln in enumerate(lines):
            if re.search(r"^\s*RX:\s*", ln):
                if i + 1 < len(lines):
                    parts = lines[i + 1].strip().split()
                    if parts:
                        rx = int(float(parts[0]))
            if re.search(r"^\s*TX:\s*", ln):
                if i + 1 < len(lines):
                    parts = lines[i + 1].strip().split()
                    if parts:
                        tx = int(float(parts[0]))
        return rx, tx
    except Exception:
        return 0, 0


def _parse_prometheus_counter_last(text: str, patterns: List[str]) -> Optional[float]:
    """Return the last match among patterns (useful for counters that appear multiple times)."""
    if not text:
        return None
    best = None
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.MULTILINE):
            try:
                best = float(m.group(1))
            except Exception:
                pass
    return best


def parse_ue_ipv4_from_ip() -> List[str]:
    try:
        import subprocess
        p = subprocess.run(
            ["bash", "-lc", "ip -o -4 addr show | awk '{print $2,$4}'"],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return []
        ips: List[str] = []
        for ln in (p.stdout or "").splitlines():
            parts = ln.strip().split()
            if len(parts) != 2:
                continue
            dev, cidr = parts
            if "uesimtun" not in dev:
                continue
            ip = cidr.split("/")[0]
            if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip):
                ips.append(ip)
        return sorted(set(ips))
    except Exception:
        return []


class RealMetrics:
    def __init__(self, cfg: RealProbeCfg):
        self.cfg = cfg
        self._last_t = time.time()

        # Track candidate interfaces for business BW proxy.
        # Legacy default: [tun_business, tun_control, tun_honeynet, veth-host] with max aggregation.
        if cfg.bw_observe_ifaces:
            cand = [str(i).strip() for i in cfg.bw_observe_ifaces if str(i).strip()]
        else:
            cand = [
                cfg.tun_business,
                cfg.tun_control,
                cfg.tun_honeynet,
                "veth-host",
            ]
        self._ifaces = [i for i in cand if os.path.exists(f"/sys/class/net/{i}")]
        if not self._ifaces:
            self._ifaces = [cfg.tun_business]
        agg = str(cfg.bw_observe_agg or "max").strip().lower()
        self._bw_observe_agg = agg if agg in ("max", "sum") else "max"

        self._last_bytes = {i: _iface_bytes(i) for i in self._ifaces}

        # ---------- Adaptive bandwidth normalization ----------
        # Real throughput can be far lower than a fixed `rate_scale_Bps` (e.g., small UDP payload,
        # few active UEs). If we always divide by a fixed 5e6 B/s, normalized `bw` becomes ~0,
        # which makes plots inconsistent with the paper's "flood reduces available bandwidth".
        #
        # We keep an EWMA baseline of observed rates and normalize against it.
        # Baseline starts from a conservative floor (5% of rate_scale_Bps).
        self._bw_baseline = max(1.0, float(cfg.rate_scale_Bps) * 0.05)
        self._bw_ema_alpha = 0.02  # slow adaptation

        # Prometheus fallback (UPF bytes counters)
        self._last_upf_bytes: Optional[float] = None
        self._last_upf_t: float = self._last_t

    def _estimate_cpu(self) -> float:
        try:
            with open("/proc/stat", "r") as f:
                ln = f.readline()
            parts = ln.split()
            if not parts or parts[0] != "cpu":
                return 0.3
            vals = list(map(int, parts[1:8]))
            total = sum(vals)
            idle = vals[3] + vals[4]

            time.sleep(0.02)

            with open("/proc/stat", "r") as f:
                ln2 = f.readline()
            parts2 = ln2.split()
            vals2 = list(map(int, parts2[1:8]))
            total2 = sum(vals2)
            idle2 = vals2[3] + vals2[4]

            dt = max(1, total2 - total)
            didle = idle2 - idle
            util = 1.0 - (didle / dt)
            return float(clip(util, 0.0, 2.0))
        except Exception:
            return 0.3

    def _estimate_bw(self) -> Tuple[float, float]:
        now = time.time()
        dt = max(1e-3, now - self._last_t)

        rates: List[float] = []
        for iface in self._ifaces:
            rx, tx = _iface_bytes(iface)
            last_rx, last_tx = self._last_bytes.get(iface, (rx, tx))
            drx = max(0, rx - last_rx)
            dtx = max(0, tx - last_tx)
            rate = (drx + dtx) / dt  # Bps
            self._last_bytes[iface] = (rx, tx)
            rates.append(float(max(0.0, rate)))
        if self._bw_observe_agg == "sum":
            best_rate = float(sum(rates))
        else:
            best_rate = float(max(rates) if rates else 0.0)

        # Fallback 1: parse from `ip -s link` if /sys shows zeros
        if best_rate <= 0.0:
            rates = []
            for iface in self._ifaces:
                rx, tx = _iface_bytes_ip_link(iface)
                last_rx, last_tx = self._last_bytes.get(iface, (rx, tx))
                drx = max(0, rx - last_rx)
                dtx = max(0, tx - last_tx)
                rate = (drx + dtx) / dt
                self._last_bytes[iface] = (rx, tx)
                rates.append(float(max(0.0, rate)))
            if self._bw_observe_agg == "sum":
                best_rate = float(sum(rates))
            else:
                best_rate = float(max(rates) if rates else 0.0)

        # Fallback 2: UPF prometheus counter
        if best_rate <= 0.0:
            text = _read_url_text(self.cfg.upf_metrics_url, timeout=1.0)
            v = _parse_prometheus_counter_last(
                text,
                patterns=[
                    r"open5gs_upf_.*bytes(?:_total)?\s+([0-9.eE+-]+)\s*$",
                    r"upf_.*bytes(?:_total)?\s+([0-9.eE+-]+)\s*$",
                ],
            )
            if v is not None:
                if self._last_upf_bytes is None:
                    self._last_upf_bytes = float(v)
                    self._last_upf_t = now
                else:
                    dt2 = max(1e-3, now - self._last_upf_t)
                    dv = max(0.0, float(v) - float(self._last_upf_bytes))
                    best_rate = dv / dt2
                    self._last_upf_bytes = float(v)
                    self._last_upf_t = now

        self._last_t = now
        rate = float(best_rate)

        # Update baseline (EWMA). Keep it non-zero.
        if rate > 0.0:
            a = float(self._bw_ema_alpha)
            self._bw_baseline = (1.0 - a) * self._bw_baseline + a * rate

        # Normalize by (2 * baseline):
        #   bw≈0.5  ~ baseline load
        #   bw→1.0  ~ >= 2x baseline (flood-ish)
        scale = max(1.0, 2.0 * float(self._bw_baseline))
        bw = float(clip(rate / scale, 0.0, 1.0))
        return bw, rate

    def _estimate_sess(self) -> float:
        text = _read_url_text(self.cfg.smf_metrics_url, timeout=1.0)
        v = _parse_prometheus_counter_last(
            text,
            patterns=[
                r"open5gs_smf_.*session.*\s+([0-9.eE+-]+)\s*$",
                r"open5gs_smf_.*sessions.*\s+([0-9.eE+-]+)\s*$",
                r"smf_.*session.*\s+([0-9.eE+-]+)\s*$",
                r"open5gs_smf_.*ue.*\s+([0-9.eE+-]+)\s*$",
                r"open5gs_smf_.*(pdu|bearer).*\s+([0-9.eE+-]+)\s*$",
            ],
        )
        if v is None:
            return 0.5
        return float(clip(float(v) / 30.0, 0.0, 1.0))

    def sample(self) -> Dict[str, Any]:
        cpu = self._estimate_cpu()
        bw, rate = self._estimate_bw()
        sess = self._estimate_sess()
        ue_ips = parse_ue_ipv4_from_ip()

        return {
            "cpu": float(cpu),
            "bw": float(bw),
            "sess": float(sess),
            "rate_Bps": float(rate),
            "bw_baseline": float(self._bw_baseline),
            "ue_ips": ue_ips,
        }



