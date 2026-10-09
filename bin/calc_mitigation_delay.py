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


COLUMNS = [
    "run_id",
    "ablation",
    "pipeline_variant",
    "t_detect_s",
    "detect_source",
    "t_mitigate_service_s",
    "delay_service_s",
    "t_mitigate_redirect_s",
    "delay_redirect_s",
    "t_mitigate_honeypot_s",
    "delay_honeypot_s",
    "t_detect_est_s",
    "delay_service_estdetect_s",
    "gp_baseline_bps",
    "gp_threshold_bps",
    "sr_threshold",
    "recover_steps",
    "detect_I_th",
    "detect_I_steps",
    "notes",
]


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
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


def _run_id(d: str) -> str:
    return os.path.basename(d.rstrip("/"))


def _normalize_rows(run_dir: str) -> List[Dict[str, Any]]:
    layered = os.path.join(run_dir, "layered_trace.csv")
    measured = os.path.join(run_dir, "measured_trace.csv")
    estimated = os.path.join(run_dir, "estimated_trace.csv")
    rows: List[Dict[str, Any]] = []

    if os.path.isfile(layered):
        rows = _load_csv(layered)
    elif os.path.isfile(measured) and os.path.isfile(estimated):
        m_rows = _load_csv(measured)
        e_rows = _load_csv(estimated)
        n = min(len(m_rows), len(e_rows))
        for i in range(n):
            merged = dict(m_rows[i])
            merged.update(e_rows[i])
            rows.append(merged)
    elif os.path.isfile(measured):
        rows = _load_csv(measured)
    else:
        return []

    out: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        rr = dict(r)
        if "k" not in rr or rr["k"] == "":
            rr["k"] = i
        if "t" not in rr or rr["t"] == "":
            rr["t"] = float(rr["k"])
        out.append(rr)
    return out


def _first_idx(rows: List[Dict[str, Any]], pred) -> Optional[int]:
    for i, r in enumerate(rows):
        if pred(r):
            return i
    return None


def _first_idx_after(rows: List[Dict[str, Any]], start_idx: int, pred) -> Optional[int]:
    for i in range(max(0, start_idx), len(rows)):
        if pred(rows[i]):
            return i
    return None


def _first_consecutive_idx_after(
    rows: List[Dict[str, Any]],
    start_idx: int,
    need: int,
    pred,
) -> Optional[int]:
    n = max(1, int(need))
    run = 0
    begin = None
    for i in range(max(0, start_idx), len(rows)):
        if pred(rows[i]):
            run += 1
            if begin is None:
                begin = i
            if run >= n:
                return begin
        else:
            run = 0
            begin = None
    return None


def _detect_main_idx(rows: List[Dict[str, Any]]) -> Tuple[Optional[int], str]:
    i_atk = _first_idx(rows, lambda r: _to_float(r.get("m_atk_pps", 0.0)) > 0.0)
    if i_atk is not None:
        return i_atk, "m_atk_pps"

    i_stage = _first_idx(
        rows,
        lambda r: str(r.get("stage_hint", r.get("e_stage", ""))).strip().lower() == "flood",
    )
    if i_stage is not None:
        return i_stage, "stage_flood"
    return None, "none"


def _detect_est_idx(rows: List[Dict[str, Any]], i_th: float, n_steps: int) -> Optional[int]:
    return _first_consecutive_idx_after(
        rows,
        0,
        need=max(1, n_steps),
        pred=lambda r: _to_float(r.get("e_I", -1.0), -1.0) >= float(i_th),
    )


def _first_delta_hit_idx(rows: List[Dict[str, Any]], detect_idx: int, key: str) -> Optional[int]:
    if not rows:
        return None
    prev = _to_float(rows[max(0, detect_idx - 1)].get(key, 0.0), 0.0)
    for i in range(max(0, detect_idx), len(rows)):
        cur = _to_float(rows[i].get(key, 0.0), 0.0)
        if cur - prev > 0:
            return i
        prev = cur
    return None


def _calc_service_mitigation_idx(
    rows: List[Dict[str, Any]],
    detect_idx: int,
    sr_th: float,
    gp_ratio: float,
    recover_steps: int,
    baseline_steps: int,
) -> Tuple[Optional[int], float, float]:
    if detect_idx is None:
        return None, math.nan, math.nan

    st = max(0, detect_idx - max(1, baseline_steps))
    pre = rows[st:detect_idx]
    gp_vals = [_to_float(r.get("m_biz_goodput_bps", 0.0), 0.0) for r in pre]
    gp_baseline = float(sum(gp_vals) / len(gp_vals)) if gp_vals else 0.0
    gp_th = float(max(0.0, gp_baseline * float(gp_ratio)))

    idx = _first_consecutive_idx_after(
        rows,
        detect_idx + 1,
        need=max(1, recover_steps),
        pred=lambda r: (
            _to_float(r.get("m_biz_success_rate", 0.0), 0.0) >= float(sr_th)
            and _to_float(r.get("m_biz_goodput_bps", 0.0), 0.0) >= gp_th
        ),
    )
    return idx, gp_baseline, gp_th


def _idx_to_t(rows: List[Dict[str, Any]], idx: Optional[int]) -> Optional[float]:
    if idx is None:
        return None
    return _to_float(rows[idx].get("t", idx), float(idx))


def _delay(t1: Optional[float], t0: Optional[float]) -> Optional[float]:
    if t1 is None or t0 is None:
        return None
    return float(t1 - t0)


def _fmt(x: Optional[float]) -> Any:
    if x is None:
        return ""
    return f"{x:.6f}"


def _row_from_run(
    run_dir: str,
    i_th: float,
    n_detect: int,
    m_recover: int,
    sr_th: float,
    gp_ratio: float,
    baseline_steps: int,
) -> Dict[str, Any]:
    rid = _run_id(run_dir)
    metrics_path = os.path.join(run_dir, "paper_core_metrics.json")
    metrics = _load_json(metrics_path) if os.path.isfile(metrics_path) else {}
    rows = _normalize_rows(run_dir)

    out: Dict[str, Any] = {k: "" for k in COLUMNS}
    out["run_id"] = metrics.get("run_id", rid)
    out["ablation"] = metrics.get("ablation", "")
    out["pipeline_variant"] = metrics.get("pipeline_variant", "")
    out["sr_threshold"] = sr_th
    out["recover_steps"] = m_recover
    out["detect_I_th"] = i_th
    out["detect_I_steps"] = n_detect

    if not rows:
        out["notes"] = "no trace rows"
        return out

    detect_idx, detect_source = _detect_main_idx(rows)
    detect_t = _idx_to_t(rows, detect_idx)
    out["detect_source"] = detect_source
    out["t_detect_s"] = _fmt(detect_t)

    svc_idx, gp_base, gp_th = _calc_service_mitigation_idx(
        rows, detect_idx if detect_idx is not None else -1, sr_th, gp_ratio, m_recover, baseline_steps
    )
    svc_t = _idx_to_t(rows, svc_idx)
    out["gp_baseline_bps"] = "" if math.isnan(gp_base) else f"{gp_base:.6f}"
    out["gp_threshold_bps"] = "" if math.isnan(gp_th) else f"{gp_th:.6f}"
    out["t_mitigate_service_s"] = _fmt(svc_t)
    out["delay_service_s"] = _fmt(_delay(svc_t, detect_t))

    red_idx = _first_delta_hit_idx(rows, detect_idx or 0, "m_redirect_pkts") if detect_idx is not None else None
    red_t = _idx_to_t(rows, red_idx)
    out["t_mitigate_redirect_s"] = _fmt(red_t)
    out["delay_redirect_s"] = _fmt(_delay(red_t, detect_t))

    hp_idx = _first_delta_hit_idx(rows, detect_idx or 0, "m_honeypot_pkts") if detect_idx is not None else None
    hp_t = _idx_to_t(rows, hp_idx)
    out["t_mitigate_honeypot_s"] = _fmt(hp_t)
    out["delay_honeypot_s"] = _fmt(_delay(hp_t, detect_t))

    det_est_idx = _detect_est_idx(rows, i_th=i_th, n_steps=n_detect)
    det_est_t = _idx_to_t(rows, det_est_idx)
    out["t_detect_est_s"] = _fmt(det_est_t)
    out["delay_service_estdetect_s"] = _fmt(_delay(svc_t, det_est_t))

    notes: List[str] = []
    if detect_idx is None:
        notes.append("detect_not_found")
    if svc_idx is None:
        notes.append("service_recover_not_found")
    if red_idx is None:
        notes.append("redirect_hit_not_found")
    if hp_idx is None:
        notes.append("honeypot_hit_not_found")
    if det_est_idx is None:
        notes.append("detect_est_not_found")
    out["notes"] = ";".join(notes)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Calculate mitigation delays from run traces")
    ap.add_argument("dirs", nargs="*", help="Run directories or globs (default auto-discover)")
    ap.add_argument("--output-csv", default=None, help="Output CSV path")
    ap.add_argument("--output-json", default=None, help="Output JSON path")
    ap.add_argument("--I-th", type=float, default=0.01, help="Threshold for est detection (e_I)")
    ap.add_argument("--N-detect", type=int, default=3, help="Consecutive steps for est detection")
    ap.add_argument("--M-recover", type=int, default=3, help="Consecutive steps for service recovery")
    ap.add_argument("--SR-th", type=float, default=0.8, help="Business success-rate threshold")
    ap.add_argument("--GP-ratio", type=float, default=0.7, help="Goodput threshold ratio vs pre-detect baseline")
    ap.add_argument("--baseline-steps", type=int, default=20, help="Pre-detect baseline window in steps")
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
        row = _row_from_run(
            run_dir=d,
            i_th=float(args.I_th),
            n_detect=int(args.N_detect),
            m_recover=int(args.M_recover),
            sr_th=float(args.SR_th),
            gp_ratio=float(args.GP_ratio),
            baseline_steps=int(args.baseline_steps),
        )
        rows.append(row)

    out_csv = args.output_csv or os.path.join(PROJECT_ROOT, "logs", "artifacts", "mitigation_delay_runs.csv")
    out_json = args.output_json or os.path.join(PROJECT_ROOT, "logs", "artifacts", "mitigation_delay_runs.json")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] mitigation delay csv -> {out_csv}")
    print(f"[OK] mitigation delay json -> {out_json}")
    print(f"[OK] runs={len(rows)}")


if __name__ == "__main__":
    main()
