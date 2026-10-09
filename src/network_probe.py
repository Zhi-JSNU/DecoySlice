from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import time
import re
import requests
import psutil
import math

from .utils import clip


@dataclass
class ProbeCfg:
    upf_metrics_url: str
    smf_metrics_url: str
    amf_metrics_url: str


def _fetch_metrics(url: str, timeout_sec: float = 1.0) -> str:
    try:
        r = requests.get(url, timeout=timeout_sec)
        if r.status_code != 200:
            return ""
        return r.text
    except Exception:
        return ""


def _find_metric(text: str, patterns) -> Optional[float]:
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                continue
    return None


_LAST = {"t": None, "bytes": None}


def probe_open5gs(cfg: ProbeCfg) -> Dict[str, float]:
    """
    关键修正：
    - bw 不再是 “bytes_total 取模”，而是 Δbytes/Δt => 速率 proxy（可解释、不会周期跳变）
    """
    upf_txt = _fetch_metrics(cfg.upf_metrics_url)
    smf_txt = _fetch_metrics(cfg.smf_metrics_url)
    amf_txt = _fetch_metrics(cfg.amf_metrics_url)

    cpu = psutil.cpu_percent(interval=None) / 100.0

    bytes_total = None
    if upf_txt:
        bytes_total = _find_metric(
            upf_txt,
            patterns=[
                r"ogstun.*_bytes_total\s+([0-9e\+\.-]+)",
                r"ogs_gtpu.*_bytes_total\s+([0-9e\+\.-]+)",
            ],
        )

    now = time.time()
    bw_norm = 0.5
    if bytes_total is not None:
        t0 = _LAST["t"]
        b0 = _LAST["bytes"]
        _LAST["t"] = now
        _LAST["bytes"] = bytes_total

        if t0 is not None and b0 is not None and now > t0:
            dt = max(1e-6, now - t0)
            dbytes = max(0.0, bytes_total - b0)
            rate_Bps = dbytes / dt

            rate_scale = 5e6  # ~40Mbps
            bw_norm = float(math.tanh(rate_Bps / rate_scale))
            bw_norm = clip(bw_norm, 0.0, 1.0)

    sess = None
    for txt in (smf_txt, amf_txt):
        if txt:
            sess = _find_metric(txt, patterns=[r"ogs_.*_sessions\s+([0-9e\+\.-]+)"])
            if sess is not None:
                break
    sess_norm = 0.5 if sess is None else clip(sess / 100.0, 0.0, 1.0)

    return {"cpu": float(cpu), "bw": float(bw_norm), "sess": float(sess_norm)}






