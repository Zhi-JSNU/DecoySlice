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


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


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
    return dts[len(dts) // 2]


def _first_idx(rows: List[Dict[str, Any]], pred) -> Optional[int]:
    for i, r in enumerate(rows):
        if pred(r):
            return i
    return None


def _detect_attack_idx(rows: List[Dict[str, Any]]) -> Optional[int]:
    # Primary, method-agnostic: first time attack pps becomes non-zero.
    i = _first_idx(rows, lambda r: (_to_float(r.get("m_atk_pps"), 0.0) or 0.0) > 0.0)
    if i is not None:
        return i
    # Fallback: if stage_hint exists and is flood.
    i = _first_idx(
        rows,
        lambda r: str(r.get("stage_hint", r.get("e_stage", ""))).strip().lower() == "flood",
    )
    return i


def _episodes(outage_flags: List[bool]) -> List[Tuple[int, int]]:
    eps: List[Tuple[int, int]] = []
    in_ep = False
    s = 0
    for i, f in enumerate(outage_flags):
        if f and not in_ep:
            in_ep = True
            s = i
        elif not f and in_ep:
            eps.append((s, i - 1))
            in_ep = False
    if in_ep:
        eps.append((s, len(outage_flags) - 1))
    return eps


def _idx_to_t(rows: List[Dict[str, Any]], idx: Optional[int]) -> Optional[float]:
    if idx is None:
        return None
    t = _to_float(rows[idx].get("t"), None)
    return t if t is not None else float(idx)


def _duration_s(rows: List[Dict[str, Any]], a: int, b: int, dt: float) -> float:
    ta = _idx_to_t(rows, a) or 0.0
    tb = _idx_to_t(rows, b) or 0.0
    if dt > 0:
        return float((tb - ta) + dt)
    return float(tb - ta)


def _row_for_run(
    run_dir: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rid = _run_id(run_dir)
    layered_path = os.path.join(run_dir, "layered_trace.csv")
    measured_path = os.path.join(run_dir, "measured_trace.csv")

    metrics = {}
    pm_path = os.path.join(run_dir, "paper_core_metrics.json")
    if os.path.isfile(pm_path):
        try:
            metrics = _load_json(pm_path)
        except Exception:
            metrics = {}

    if os.path.isfile(layered_path):
        rows = _load_csv(layered_path)
    elif os.path.isfile(measured_path):
        rows = _load_csv(measured_path)
    else:
        return {
            "run_id": rid,
            "t_detect_s": "",
            "service_outage_prob_attack": "",
            "service_outage_prob_full": "",
            "max_outage_duration_s": "",
            "first_outage_t_s": "",
            "outage_episode_count": "",
            "gp_baseline_bps": "",
            "gp_fail_threshold_bps": "",
            "sr_fail_threshold": args.SR_fail_th,
            "notes": "no_trace_csv",
        }

    notes: List[str] = []
    if not rows:
        return {
            "run_id": rid,
            "t_detect_s": "",
            "service_outage_prob_attack": "",
            "service_outage_prob_full": "",
            "max_outage_duration_s": "",
            "first_outage_t_s": "",
            "outage_episode_count": "",
            "gp_baseline_bps": "",
            "gp_fail_threshold_bps": "",
            "sr_fail_threshold": args.SR_fail_th,
            "notes": "empty_trace",
        }

    # Resolve attack detection anchor.
    detect_idx = _detect_attack_idx(rows)
    dt = _median_dt(rows)
    t_detect = _idx_to_t(rows, detect_idx)

    pre = baseline_window(rows=rows, detect_idx=detect_idx, baseline_steps=int(args.baseline_steps))
    baseline_gp = mean_key(pre, "m_biz_goodput_bps")
    baseline_rtt = mean_key(pre, "m_biz_rtt_p95_ms")
    if baseline_gp is None:
        notes.append("gp_baseline_not_found_or_detect_missing")
    if baseline_rtt is None:
        notes.append("rtt_baseline_not_found_or_detect_missing")
    gp_fail_th = float(baseline_gp) * float(args.GP_fail_ratio) if baseline_gp is not None else None

    rule_cfg = OutageRuleCfg(
        sr_fail_th=float(args.SR_fail_th),
        gp_fail_ratio=float(args.GP_fail_ratio),
        rtt_baseline_mult=float(args.rtt_baseline_mult),
        rtt_sla_ms=float(args.rtt_sla_ms),
        rtt_sla_mult=float(args.rtt_sla_mult),
        required_conditions=int(args.required_conditions),
        enter_consecutive=int(args.enter_consecutive),
        recover_consecutive=int(args.recover_consecutive),
    )
    flags = compute_outage_flags(rows=rows, cfg=rule_cfg, gp_baseline_bps=baseline_gp, rtt_baseline_ms=baseline_rtt)

    total = len(flags)
    full_prob = float(sum(1 for f in flags if f) / total) if total > 0 else math.nan

    attack_prob = math.nan
    if detect_idx is not None:
        win = flags[detect_idx:]
        attack_prob = float(sum(1 for f in win if f) / len(win)) if win else math.nan
    else:
        notes.append("detect_not_found_for_attack_window")

    eps = _episodes(flags)
    outage_cnt = len(eps)
    if outage_cnt == 0:
        notes.append("no_outage_episode")
        return {
            "run_id": rid,
            "t_detect_s": "" if t_detect is None else float(t_detect),
            "service_outage_prob_attack": "" if math.isnan(attack_prob) else attack_prob,
            "service_outage_prob_full": full_prob,
            "max_outage_duration_s": "",
            "first_outage_t_s": "",
            "outage_episode_count": 0,
            "gp_baseline_bps": "" if baseline_gp is None else baseline_gp,
            "gp_fail_threshold_bps": "" if gp_fail_th is None else gp_fail_th,
            "sr_fail_threshold": args.SR_fail_th,
            "notes": ";".join(notes),
        }

    first_ep = eps[0]
    first_t = _idx_to_t(rows, first_ep[0])
    max_dur = 0.0
    mean_dur = 0.0
    durs: List[float] = []
    for a, b in eps:
        d = _duration_s(rows, a, b, dt=dt)
        durs.append(d)
        if d > max_dur:
            max_dur = d
    mean_dur = float(sum(durs) / len(durs)) if durs else 0.0

    return {
        "run_id": metrics.get("run_id", rid),
        "t_detect_s": "" if t_detect is None else float(t_detect),
        "service_outage_prob_attack": "" if math.isnan(attack_prob) else attack_prob,
        "service_outage_prob_full": full_prob,
        "max_outage_duration_s": max_dur,
        "first_outage_t_s": "" if first_t is None else float(first_t),
        "outage_episode_count": outage_cnt,
        "mean_outage_duration_s": mean_dur,
        "gp_baseline_bps": "" if baseline_gp is None else baseline_gp,
        "gp_fail_threshold_bps": "" if gp_fail_th is None else gp_fail_th,
        "sr_fail_threshold": args.SR_fail_th,
        "notes": ";".join(notes) if notes else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calculate service outage probability from traces")
    ap.add_argument("dirs", nargs="*", help="Run directories or globs (default auto-discover)")
    ap.add_argument("--output-csv", default=None, help="Output CSV path")
    ap.add_argument("--output-json", default=None, help="Output JSON path")

    ap.add_argument("--SR-fail-th", type=float, default=0.85, help="Condition#1: outage candidate if success_rate < SR_fail_th")
    ap.add_argument("--GP-fail-ratio", type=float, default=0.70, help="Condition#2: outage candidate if goodput < baseline_goodput * ratio")
    ap.add_argument("--baseline-steps", type=int, default=20, help="Baseline window before T_detect (in steps)")
    ap.add_argument("--rtt-sla-ms", type=float, default=180.0, help="Service RTT SLA baseline (ms)")
    ap.add_argument("--rtt-sla-mult", type=float, default=1.2, help="Condition#3 term A: RTT > rtt_sla_mult * rtt_sla_ms")
    ap.add_argument("--rtt-baseline-mult", type=float, default=1.8, help="Condition#3 term B: RTT > rtt_baseline_mult * baseline_rtt")
    ap.add_argument("--required-conditions", type=int, default=2, help="Require at least N conditions to mark bad step")
    ap.add_argument("--enter-consecutive", type=int, default=3, help="Consecutive bad steps to enter outage")
    ap.add_argument("--recover-consecutive", type=int, default=2, help="Consecutive good steps to recover from outage")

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
    for d in run_dirs:
        rows.append(_row_for_run(d, args))

    out_csv = args.output_csv or os.path.join(PROJECT_ROOT, "logs", "artifacts", "service_outage_runs.csv")
    out_json = args.output_json or os.path.join(PROJECT_ROOT, "logs", "artifacts", "service_outage_runs.json")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    # Keep column order stable
    fieldnames = [
        "run_id",
        "t_detect_s",
        "service_outage_prob_attack",
        "service_outage_prob_full",
        "max_outage_duration_s",
        "first_outage_t_s",
        "outage_episode_count",
        "mean_outage_duration_s",
        "gp_baseline_bps",
        "gp_fail_threshold_bps",
        "sr_fail_threshold",
        "notes",
    ]

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] service outage csv -> {out_csv}")
    print(f"[OK] service outage json -> {out_json}")
    print(f"[OK] runs={len(rows)}")


if __name__ == "__main__":
    main()

