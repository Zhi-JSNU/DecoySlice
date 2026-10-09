#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.outage_logic import OutageRuleCfg, baseline_window, compute_outage_flags, mean_key


def _to_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    if x is None:
        return default
    if isinstance(x, float):
        return x
    if isinstance(x, int):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return default
    try:
        return float(s)
    except Exception:
        return default


def _load_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _discover_runs(artifact_root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(artifact_root, "pipeline-real-*")))


def _run_id(run_dir: str) -> str:
    return os.path.basename(run_dir.rstrip("/"))


def _median_dt(rows: List[Dict[str, Any]]) -> float:
    ts: List[float] = []
    for r in rows:
        t = _to_float(r.get("t"), None)
        if t is not None:
            ts.append(t)
    if len(ts) < 2:
        return 0.0
    dts = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    dts = [d for d in dts if d > 0]
    if not dts:
        return 0.0
    dts.sort()
    return float(dts[len(dts) // 2])


def _first_idx(rows: List[Dict[str, Any]], pred) -> Optional[int]:
    for i, r in enumerate(rows):
        if pred(r):
            return i
    return None


def _mean(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals: List[float] = []
    for r in rows:
        v = _to_float(r.get(key), None)
        if v is None:
            continue
        vals.append(v)
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _min(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals: List[float] = []
    for r in rows:
        v = _to_float(r.get(key), None)
        if v is None:
            continue
        vals.append(v)
    if not vals:
        return None
    return float(min(vals))


def _max(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals: List[float] = []
    for r in rows:
        v = _to_float(r.get(key), None)
        if v is None:
            continue
        vals.append(v)
    if not vals:
        return None
    return float(max(vals))


def _sum_loss_area(rows: List[Dict[str, Any]], key_gp: str, baseline_gp: float, dt: float) -> Optional[float]:
    if dt <= 0:
        return None
    area = 0.0
    seen = False
    for r in rows:
        gp = _to_float(r.get(key_gp), None)
        if gp is None:
            continue
        seen = True
        gap = max(0.0, baseline_gp - float(gp))
        area += gap * dt
    return area if seen else None


def _compute_outage_attack_prob(
    rows: List[Dict[str, Any]],
    attack_start_idx: int,
    sr_fail_th: float,
    gp_baseline_bps: Optional[float],
    gp_fail_ratio: float,
    rtt_baseline_ms: Optional[float],
    rtt_sla_ms: float,
    rtt_sla_mult: float,
    rtt_baseline_mult: float,
    required_conditions: int,
    enter_consecutive: int,
    recover_consecutive: int,
) -> Tuple[Optional[float], Optional[float], Optional[int], str]:
    """
    Return:
      service_outage_prob_attack,
      max_outage_duration_s,
      outage_episode_count,
      note
    """
    if not rows:
        return None, None, None, "empty_rows"
    dt = _median_dt(rows)
    if dt <= 0:
        dt = 0.5  # best-effort fallback

    if gp_baseline_bps is None:
        return None, None, None, "gp_baseline_missing"
    rule_cfg = OutageRuleCfg(
        sr_fail_th=float(sr_fail_th),
        gp_fail_ratio=float(gp_fail_ratio),
        rtt_baseline_mult=float(rtt_baseline_mult),
        rtt_sla_ms=float(rtt_sla_ms),
        rtt_sla_mult=float(rtt_sla_mult),
        required_conditions=int(required_conditions),
        enter_consecutive=int(enter_consecutive),
        recover_consecutive=int(recover_consecutive),
    )
    flags = compute_outage_flags(
        rows=rows,
        cfg=rule_cfg,
        gp_baseline_bps=gp_baseline_bps,
        rtt_baseline_ms=rtt_baseline_ms,
    )

    win = flags[attack_start_idx:]
    if not win:
        return None, None, None, "empty_attack_window"

    prob = float(sum(1 for f in win if f) / len(win))

    # Episodes (consecutive outage) duration.
    eps: List[Tuple[int, int]] = []
    in_ep = False
    s = 0
    for i in range(attack_start_idx, len(flags)):
        f = flags[i]
        if f and not in_ep:
            in_ep = True
            s = i
        elif not f and in_ep:
            eps.append((s, i - 1))
            in_ep = False
    if in_ep:
        eps.append((s, len(flags) - 1))

    max_dur = 0.0
    for a, b in eps:
        ta = _to_float(rows[a].get("t"), None)
        tb = _to_float(rows[b].get("t"), None)
        if ta is None or tb is None:
            continue
        d = float(tb - ta) + (dt if dt > 0 else 0.0)
        if d > max_dur:
            max_dur = d

    gp_fail_th = float(gp_baseline_bps) * float(gp_fail_ratio)
    return prob, (max_dur if eps else None), (len(eps) if eps else 0), f"gp_fail_th={gp_fail_th}"


def _row_for_run(
    run_dir: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rid = _run_id(run_dir)
    layered_path = os.path.join(run_dir, "layered_trace.csv")
    measured_path = os.path.join(run_dir, "measured_trace.csv")

    if os.path.isfile(layered_path):
        rows = _load_csv(layered_path)
    elif os.path.isfile(measured_path):
        rows = _load_csv(measured_path)
    else:
        return {
            "run_id": rid,
            "t_detect_s": "",
            "biz_success_baseline": "",
            "biz_success_drop_mean": "",
            "biz_success_drop_max": "",
            "biz_goodput_baseline_bps": "",
            "biz_goodput_drop_mean_bps": "",
            "biz_goodput_drop_ratio_mean": "",
            "biz_goodput_loss_area": "",
            "biz_rtt_p95_baseline_ms": "",
            "biz_rtt_p95_increase_mean_ms": "",
            "biz_rtt_p95_increase_max_ms": "",
            "service_outage_prob_attack": "",
            "max_outage_duration_s": "",
            "benign_misredirect_rate": "",
            "notes": "no_trace_csv",
        }

    if not rows:
        return {
            "run_id": rid,
            "t_detect_s": "",
            "biz_success_baseline": "",
            "biz_success_drop_mean": "",
            "biz_success_drop_max": "",
            "biz_goodput_baseline_bps": "",
            "biz_goodput_drop_mean_bps": "",
            "biz_goodput_drop_ratio_mean": "",
            "biz_goodput_loss_area": "",
            "biz_rtt_p95_baseline_ms": "",
            "biz_rtt_p95_increase_mean_ms": "",
            "biz_rtt_p95_increase_max_ms": "",
            "service_outage_prob_attack": "",
            "max_outage_duration_s": "",
            "benign_misredirect_rate": "",
            "notes": "empty_trace",
        }

    detect_idx = _first_idx(rows, lambda r: (_to_float(r.get("m_atk_pps"), 0.0) or 0.0) > 0.0)
    dt = _median_dt(rows)

    notes: List[str] = []
    if detect_idx is None:
        notes.append("detect_not_found")
        t_detect = None
    else:
        t_detect = _to_float(rows[detect_idx].get("t"), None)

    # Baseline window.
    baseline_rows = baseline_window(rows=rows, detect_idx=detect_idx, baseline_steps=int(args.baseline_steps))

    attack_rows = rows[detect_idx:] if detect_idx is not None else []

    def _fmt_opt(x: Optional[float]) -> Any:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        return x

    # Baseline metrics.
    biz_success_baseline = _mean(baseline_rows, "m_biz_success_rate") if baseline_rows else None
    biz_goodput_baseline_bps = _mean(baseline_rows, "m_biz_goodput_bps") if baseline_rows else None
    biz_rtt_p95_baseline_ms = mean_key(baseline_rows, "m_biz_rtt_p95_ms") if baseline_rows else None

    # Attack metrics.
    biz_success_attack_mean = _mean(attack_rows, "m_biz_success_rate") if attack_rows else None
    biz_success_attack_min = _min(attack_rows, "m_biz_success_rate") if attack_rows else None
    biz_goodput_attack_mean = _mean(attack_rows, "m_biz_goodput_bps") if attack_rows else None
    biz_rtt_p95_attack_mean = _mean(attack_rows, "m_biz_rtt_p95_ms") if attack_rows else None
    biz_rtt_p95_attack_max = _max(attack_rows, "m_biz_rtt_p95_ms") if attack_rows else None

    # Drops / increases (baseline - attack, attack - baseline).
    biz_success_drop_mean = None
    if biz_success_baseline is not None and biz_success_attack_mean is not None:
        biz_success_drop_mean = float(biz_success_baseline) - float(biz_success_attack_mean)

    biz_success_drop_max = None
    if biz_success_baseline is not None and biz_success_attack_min is not None:
        biz_success_drop_max = float(biz_success_baseline) - float(biz_success_attack_min)

    biz_goodput_drop_mean_bps = None
    if biz_goodput_baseline_bps is not None and biz_goodput_attack_mean is not None:
        biz_goodput_drop_mean_bps = float(biz_goodput_baseline_bps) - float(biz_goodput_attack_mean)

    biz_goodput_drop_ratio_mean = None
    if biz_goodput_baseline_bps is not None and biz_goodput_baseline_bps != 0 and attack_rows:
        ratios: List[float] = []
        for r in attack_rows:
            gp = _to_float(r.get("m_biz_goodput_bps"), None)
            if gp is None:
                continue
            ratios.append(max(0.0, (float(biz_goodput_baseline_bps) - float(gp)) / float(biz_goodput_baseline_bps)))
        if ratios:
            biz_goodput_drop_ratio_mean = float(sum(ratios) / len(ratios))

    biz_goodput_loss_area = None
    if biz_goodput_baseline_bps is not None and attack_rows:
        biz_goodput_loss_area = _sum_loss_area(
            attack_rows, "m_biz_goodput_bps", float(biz_goodput_baseline_bps), dt if dt > 0 else 0.5
        )

    biz_rtt_p95_increase_mean_ms = None
    if biz_rtt_p95_baseline_ms is not None and biz_rtt_p95_attack_mean is not None:
        biz_rtt_p95_increase_mean_ms = float(biz_rtt_p95_attack_mean) - float(biz_rtt_p95_baseline_ms)

    biz_rtt_p95_increase_max_ms = None
    if biz_rtt_p95_baseline_ms is not None and biz_rtt_p95_attack_max is not None:
        biz_rtt_p95_increase_max_ms = float(biz_rtt_p95_attack_max) - float(biz_rtt_p95_baseline_ms)

    # Outage supplemental (reuse outage rule from service_outage.py default style).
    # Attack-window statistics are from detect_idx to end (prob attack) and max episode duration.
    service_outage_prob_attack = ""
    max_outage_duration_s = ""
    if detect_idx is not None:
        prob, max_dur, _, note = _compute_outage_attack_prob(
            rows=rows,
            attack_start_idx=detect_idx,
            sr_fail_th=float(args.SR_fail_th),
            gp_baseline_bps=biz_goodput_baseline_bps,
            gp_fail_ratio=float(args.GP_fail_ratio),
            rtt_baseline_ms=biz_rtt_p95_baseline_ms,
            rtt_sla_ms=float(args.rtt_sla_ms),
            rtt_sla_mult=float(args.rtt_sla_mult),
            rtt_baseline_mult=float(args.rtt_baseline_mult),
            required_conditions=int(args.required_conditions),
            enter_consecutive=int(args.enter_consecutive),
            recover_consecutive=int(args.recover_consecutive),
        )
        if prob is not None:
            service_outage_prob_attack = float(prob)
        if max_dur is not None:
            max_outage_duration_s = float(max_dur)
        if note and note.startswith("gp_fail_th="):
            # keep silent; the main notes below are sufficient
            pass

    # Misredirect rate: not computable reliably from current available trace fields.
    benign_misredirect_rate = ""  # keep empty
    notes.append("benign_misredirect_rate_not_defined (business probe lacks path attribution)")

    # Notes for missing baselines.
    if detect_idx is None:
        notes.append("no_attack_window")
    if biz_success_baseline is None:
        notes.append("biz_success_baseline_missing")
    if biz_goodput_baseline_bps is None:
        notes.append("biz_goodput_baseline_missing")
    if biz_rtt_p95_baseline_ms is None and "m_biz_rtt_p95_ms" in rows[0]:
        notes.append("biz_rtt_p95_baseline_missing")

    return {
        "run_id": rid,
        "t_detect_s": "" if t_detect is None else float(t_detect),
        "biz_success_baseline": _fmt_opt(biz_success_baseline),
        "biz_success_drop_mean": _fmt_opt(biz_success_drop_mean),
        "biz_success_drop_max": _fmt_opt(biz_success_drop_max),
        "biz_goodput_baseline_bps": _fmt_opt(biz_goodput_baseline_bps),
        "biz_goodput_drop_mean_bps": _fmt_opt(biz_goodput_drop_mean_bps),
        "biz_goodput_drop_ratio_mean": _fmt_opt(biz_goodput_drop_ratio_mean),
        "biz_goodput_loss_area": _fmt_opt(biz_goodput_loss_area),
        "biz_rtt_p95_baseline_ms": _fmt_opt(biz_rtt_p95_baseline_ms),
        "biz_rtt_p95_increase_mean_ms": _fmt_opt(biz_rtt_p95_increase_mean_ms),
        "biz_rtt_p95_increase_max_ms": _fmt_opt(biz_rtt_p95_increase_max_ms),
        "service_outage_prob_attack": service_outage_prob_attack,
        "max_outage_duration_s": max_outage_duration_s,
        "benign_misredirect_rate": benign_misredirect_rate,
        "notes": ";".join([n for n in notes if n]),
    }


def _error_row_for_run(run_dir: str, reason: str) -> Dict[str, Any]:
    """Return a stable CSV row so run coverage is never silently lost."""
    rid = _run_id(run_dir)
    return {
        "run_id": rid,
        "t_detect_s": "",
        "biz_success_baseline": "",
        "biz_success_drop_mean": "",
        "biz_success_drop_max": "",
        "biz_goodput_baseline_bps": "",
        "biz_goodput_drop_mean_bps": "",
        "biz_goodput_drop_ratio_mean": "",
        "biz_goodput_loss_area": "",
        "biz_rtt_p95_baseline_ms": "",
        "biz_rtt_p95_increase_mean_ms": "",
        "biz_rtt_p95_increase_max_ms": "",
        "service_outage_prob_attack": "",
        "max_outage_duration_s": "",
        "benign_misredirect_rate": "",
        "notes": f"calc_exception:{reason}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calculate benign traffic impact from traces (post-processing)")
    ap.add_argument("dirs", nargs="*", help="Run directories or globs (default auto-discover)")
    ap.add_argument("--baseline-steps", type=int, default=20, help="Baseline window size before T_detect (steps)")
    ap.add_argument("--SR-fail-th", type=float, default=0.85, help="Condition#1: m_biz_success_rate < SR_fail_th")
    ap.add_argument("--GP-fail-ratio", type=float, default=0.70, help="Condition#2: m_biz_goodput_bps < baseline * ratio")
    ap.add_argument("--rtt-sla-ms", type=float, default=180.0, help="Service RTT SLA baseline (ms)")
    ap.add_argument("--rtt-sla-mult", type=float, default=1.2, help="Condition#3 term A multiplier")
    ap.add_argument("--rtt-baseline-mult", type=float, default=1.8, help="Condition#3 term B multiplier")
    ap.add_argument("--required-conditions", type=int, default=2, help="Require at least N conditions")
    ap.add_argument("--enter-consecutive", type=int, default=3, help="Consecutive bad steps to enter outage")
    ap.add_argument("--recover-consecutive", type=int, default=2, help="Consecutive good steps to recover outage")
    ap.add_argument("--output-csv", default=None, help="Output CSV path")
    ap.add_argument("--output-json", default=None, help="Output JSON path")
    args = ap.parse_args()

    if args.dirs:
        run_dirs: List[str] = []
        for d in args.dirs:
            if os.path.isdir(d):
                run_dirs.append(d)
            else:
                run_dirs.extend(sorted(glob.glob(d)))
    else:
        run_dirs = _discover_runs(os.path.join(PROJECT_ROOT, "logs", "artifacts"))

    if not run_dirs:
        print("No run directories found.", file=sys.stderr)
        sys.exit(1)

    rows: List[Dict[str, Any]] = []
    exception_count = 0
    for d in run_dirs:
        try:
            rows.append(_row_for_run(d, args))
        except Exception as e:
            exception_count += 1
            rows.append(_error_row_for_run(d, reason=repr(e)))

    out_csv = args.output_csv or os.path.join(PROJECT_ROOT, "logs", "artifacts", "benign_impact_runs.csv")
    out_json = args.output_json or os.path.join(PROJECT_ROOT, "logs", "artifacts", "benign_impact_runs.json")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    fieldnames = [
        "run_id",
        "t_detect_s",
        "biz_success_baseline",
        "biz_success_drop_mean",
        "biz_success_drop_max",
        "biz_goodput_baseline_bps",
        "biz_goodput_drop_mean_bps",
        "biz_goodput_drop_ratio_mean",
        "biz_goodput_loss_area",
        "biz_rtt_p95_baseline_ms",
        "biz_rtt_p95_increase_mean_ms",
        "biz_rtt_p95_increase_max_ms",
        "service_outage_prob_attack",
        "max_outage_duration_s",
        "benign_misredirect_rate",
        "notes",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] benign impact csv -> {out_csv}")
    print(f"[OK] benign impact json -> {out_json}")
    print(f"[OK] runs={len(rows)}")
    if exception_count > 0:
        print(f"[WARN] runs_with_calc_exception={exception_count} (rows kept with calc_exception notes)")


if __name__ == "__main__":
    main()

