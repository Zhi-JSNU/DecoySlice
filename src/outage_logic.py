from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def to_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    if x is None:
        return default
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return default
    try:
        return float(s)
    except Exception:
        return default


@dataclass
class OutageRuleCfg:
    sr_fail_th: float = 0.85
    gp_fail_ratio: float = 0.70
    rtt_baseline_mult: float = 1.8
    rtt_sla_ms: float = 180.0
    rtt_sla_mult: float = 1.2
    required_conditions: int = 2
    enter_consecutive: int = 3
    recover_consecutive: int = 2


def baseline_window(rows: List[Dict[str, Any]], detect_idx: Optional[int], baseline_steps: int) -> List[Dict[str, Any]]:
    if detect_idx is None:
        return []
    st = max(0, int(detect_idx) - max(1, int(baseline_steps)))
    return rows[st:int(detect_idx)]


def mean_key(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals: List[float] = []
    for r in rows:
        v = to_float(r.get(key), None)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def condition_count(
    row: Dict[str, Any],
    cfg: OutageRuleCfg,
    gp_baseline_bps: Optional[float],
    rtt_baseline_ms: Optional[float],
) -> int:
    sr = to_float(row.get("m_biz_success_rate"), None)
    gp = to_float(row.get("m_biz_goodput_bps"), None)
    rtt = to_float(row.get("m_biz_rtt_p95_ms"), None)

    c1 = (sr is not None) and (float(sr) < float(cfg.sr_fail_th))
    c2 = (gp is not None) and (gp_baseline_bps is not None) and (float(gp) < float(gp_baseline_bps) * float(cfg.gp_fail_ratio))
    rtt_th_candidates: List[float] = [float(cfg.rtt_sla_mult) * float(cfg.rtt_sla_ms)]
    if rtt_baseline_ms is not None:
        rtt_th_candidates.append(float(cfg.rtt_baseline_mult) * float(rtt_baseline_ms))
    rtt_th = max(rtt_th_candidates) if rtt_th_candidates else float(cfg.rtt_sla_ms)
    c3 = (rtt is not None) and (float(rtt) > rtt_th)
    return int(c1) + int(c2) + int(c3)


def compute_outage_flags(
    rows: List[Dict[str, Any]],
    cfg: OutageRuleCfg,
    gp_baseline_bps: Optional[float],
    rtt_baseline_ms: Optional[float],
) -> List[bool]:
    flags: List[bool] = []
    state = False
    enter_streak = 0
    recover_streak = 0
    need_n = max(1, int(cfg.required_conditions))
    enter_n = max(1, int(cfg.enter_consecutive))
    recover_n = max(1, int(cfg.recover_consecutive))

    for row in rows:
        cond_n = condition_count(row, cfg, gp_baseline_bps=gp_baseline_bps, rtt_baseline_ms=rtt_baseline_ms)
        bad = cond_n >= need_n
        if not state:
            enter_streak = (enter_streak + 1) if bad else 0
            if enter_streak >= enter_n:
                state = True
                recover_streak = 0
        else:
            recover_streak = (recover_streak + 1) if (not bad) else 0
            if recover_streak >= recover_n:
                state = False
                enter_streak = 0
        flags.append(bool(state))
    return flags
