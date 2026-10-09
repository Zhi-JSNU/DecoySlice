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


def _run_id(d: str) -> str:
    return os.path.basename(d.rstrip("/"))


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


def _idx_to_t(rows: List[Dict[str, Any]], idx: Optional[int], fallback: Optional[float] = None) -> Optional[float]:
    if idx is None:
        return fallback
    t = _to_float(rows[idx].get("t"), None)
    return t if t is not None else float(idx)


def _window_sum(rows: List[Dict[str, Any]], start: int, end_inclusive: int, key: str) -> Optional[float]:
    if not rows or start < 0 or start >= len(rows):
        return None
    end_inclusive = min(end_inclusive, len(rows) - 1)
    if end_inclusive < start:
        return None
    s = 0.0
    any_seen = False
    for i in range(start, end_inclusive + 1):
        v = _to_float(rows[i].get(key), None)
        if v is None:
            continue
        any_seen = True
        s += float(v)
    return s if any_seen else None


def _window_mean(rows: List[Dict[str, Any]], start: int, end_inclusive: int, key: str) -> Optional[float]:
    if not rows or start < 0 or start >= len(rows):
        return None
    end_inclusive = min(end_inclusive, len(rows) - 1)
    if end_inclusive < start:
        return None
    s = 0.0
    n = 0
    for i in range(start, end_inclusive + 1):
        v = _to_float(rows[i].get(key), None)
        if v is None:
            continue
        n += 1
        s += float(v)
    return s / n if n > 0 else None


def _duration_attack_s(rows: List[Dict[str, Any]], start_idx: Optional[int], dt: float) -> Optional[float]:
    if not rows or start_idx is None:
        return None
    t0 = _idx_to_t(rows, start_idx, None)
    t_last = _idx_to_t(rows, len(rows) - 1, None)
    if t0 is None or t_last is None:
        return None
    if dt > 0:
        return float(t_last - t0 + dt)
    return float(t_last - t0)


def _delta_from_first_last(rows: List[Dict[str, Any]], start_idx: int, end_idx: int, key: str) -> Optional[float]:
    if not rows:
        return None
    start_idx = max(0, min(start_idx, len(rows) - 1))
    end_idx = max(0, min(end_idx, len(rows) - 1))
    if end_idx < start_idx:
        return None
    v0 = _to_float(rows[start_idx].get(key), None)
    v1 = _to_float(rows[end_idx].get(key), None)
    if v0 is None or v1 is None:
        return None
    return float(v1 - v0)


def _calc_defense_cost_for_run(
    run_dir: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    rid = _run_id(run_dir)
    layered_path = os.path.join(run_dir, "layered_trace.csv")
    paper_metrics_path = os.path.join(run_dir, "paper_core_metrics.json")

    metrics: Dict[str, Any] = {}
    if os.path.isfile(paper_metrics_path):
        try:
            metrics = _load_json(paper_metrics_path)
        except Exception:
            metrics = {}

    if not os.path.isfile(layered_path):
        return {
            "run_id": rid,
            "t_detect_s": "",
            "protected_pkts": "",
            "protected_bytes": "",
            "cpu_mean_attack": "",
            "cpu_area_attack": "",
            "cpu_cost_per_protected_pkt": "",
            "cpu_cost_per_protected_byte": "",
            "biz_loss_area": "",
            "biz_loss_per_protected_pkt": "",
            "biz_loss_per_protected_byte": "",
            "gp_baseline_bps": "",
            "gp_fail_threshold_bps": "",
            "attack_window_s": "",
            "notes": "no_layered_trace",
        }

    rows = _load_csv(layered_path)
    if not rows:
        return {
            "run_id": rid,
            "t_detect_s": "",
            "protected_pkts": "",
            "protected_bytes": "",
            "cpu_mean_attack": "",
            "cpu_area_attack": "",
            "cpu_cost_per_protected_pkt": "",
            "cpu_cost_per_protected_byte": "",
            "biz_loss_area": "",
            "biz_loss_per_protected_pkt": "",
            "biz_loss_per_protected_byte": "",
            "gp_baseline_bps": "",
            "gp_fail_threshold_bps": "",
            "attack_window_s": "",
            "notes": "empty_trace",
        }

    dt = _median_dt(rows)

    # Detection anchor: first time attack pps becomes >0.
    detect_idx = _first_idx(rows, lambda r: (_to_float(r.get("m_atk_pps"), 0.0) or 0.0) > 0.0)
    t_detect = _idx_to_t(rows, detect_idx)

    # Define attack window: [detect_idx, end]
    start_idx = detect_idx if detect_idx is not None else None
    end_idx = len(rows) - 1

    attack_window_s = _duration_attack_s(rows, start_idx, dt) if start_idx is not None else None

    # CPU cost: mean and area during attack window.
    cpu_mean = _window_mean(rows, start_idx or 0, end_idx, "m_cpu") if start_idx is not None else None
    cpu_sum = _window_sum(rows, start_idx or 0, end_idx, "m_cpu") if start_idx is not None else None
    cpu_area = (cpu_sum * dt) if (cpu_sum is not None and dt > 0) else None

    # Protection reward (protected pkts/bytes).
    # New semantics:
    # - redirect/honeypot keep original meaning for decoy paths
    # - effective provides a cross-model comparable protected-bytes proxy
    #   by combining redirection evidence and preserved benign business bytes.
    protected_source = str(args.protected_source).strip().lower()
    protected_pkts: Optional[float] = None
    protected_bytes: Optional[float] = None
    honeypot_pkts = _delta_from_first_last(rows, start_idx or 0, end_idx, "m_honeypot_pkts")
    honeypot_bytes = _delta_from_first_last(rows, start_idx or 0, end_idx, "m_honeypot_bytes")
    redirect_pkts = _window_sum(rows, start_idx or 0, end_idx, "m_redirect_delta_pkts")
    redirect_bytes = _window_sum(rows, start_idx or 0, end_idx, "m_redirect_bytes")
    if redirect_pkts is None:
        redirect_pkts = _delta_from_first_last(rows, start_idx or 0, end_idx, "m_redirect_pkts")
    biz_ok_pkts = _window_sum(rows, start_idx or 0, end_idx, "m_biz_ok_pkts")
    biz_preserved_bytes = None
    if dt > 0:
        biz_preserved_bytes = _window_sum(rows, start_idx or 0, end_idx, "m_biz_goodput_bps")
        if biz_preserved_bytes is not None:
            biz_preserved_bytes = float(biz_preserved_bytes) * float(dt)

    if protected_source == "honeypot":
        protected_pkts = honeypot_pkts
        protected_bytes = honeypot_bytes
    elif protected_source == "redirect":
        protected_pkts = redirect_pkts
        protected_bytes = redirect_bytes if (redirect_bytes is not None and redirect_bytes > 0) else honeypot_bytes
    elif protected_source == "effective":
        cands_pkts = [x for x in [redirect_pkts, honeypot_pkts, biz_ok_pkts] if x is not None]
        cands_bytes = [x for x in [redirect_bytes, honeypot_bytes, biz_preserved_bytes] if x is not None]
        protected_pkts = float(max(cands_pkts)) if cands_pkts else None
        protected_bytes = float(max(cands_bytes)) if cands_bytes else None
    else:
        protected_pkts = honeypot_pkts
        protected_bytes = honeypot_bytes

    # CPU unit costs.
    cpu_cost_per_pkt = None
    cpu_cost_per_byte = None
    if protected_pkts is not None and protected_pkts > 0 and cpu_area is not None:
        cpu_cost_per_pkt = float(cpu_area / protected_pkts)
    if protected_bytes is not None and protected_bytes > 0 and cpu_area is not None:
        cpu_cost_per_byte = float(cpu_area / protected_bytes)

    # Biz loss (optional) in attack window: baseline - actual positive part.
    biz_loss_area = None
    biz_loss_per_pkt = None
    biz_loss_per_byte = None

    # Baseline goodput from window before detection.
    baseline_gp = None
    gp_fail_th = None
    if start_idx is not None:
        st = max(0, int(start_idx) - max(1, int(args.baseline_steps)))
        pre = rows[st:start_idx] if start_idx > st else []
        gps: List[float] = []
        for r in pre:
            v = _to_float(r.get("m_biz_goodput_bps"), None)
            if v is not None:
                gps.append(float(v))
        if gps:
            baseline_gp = float(sum(gps) / len(gps))
            gp_fail_th = baseline_gp * float(args.gp_fail_ratio)

    if bool(args.use_biz_loss) and start_idx is not None and baseline_gp is not None and dt > 0:
        loss = 0.0
        seen_any = False
        for i in range(start_idx or 0, end_idx + 1):
            gp = _to_float(rows[i].get("m_biz_goodput_bps"), None)
            if gp is None:
                continue
            seen_any = True
            gap = max(0.0, float(baseline_gp) - float(gp))
            loss += gap * dt
        biz_loss_area = loss if seen_any else None
        if biz_loss_area is not None and protected_pkts is not None and protected_pkts > 0:
            biz_loss_per_pkt = float(biz_loss_area / protected_pkts)
        if biz_loss_area is not None and protected_bytes is not None and protected_bytes > 0:
            biz_loss_per_byte = float(biz_loss_area / protected_bytes)

    notes: List[str] = []
    if detect_idx is None:
        notes.append("detect_not_found")
    if protected_pkts is None:
        notes.append("protected_pkts_missing")
    if protected_source in ("redirect", "effective") and protected_bytes is None:
        notes.append("protected_bytes_unavailable")
    if cpu_area is None:
        notes.append("cpu_area_unavailable")
    if bool(args.use_biz_loss) and args.baseline_steps is not None and baseline_gp is None:
        notes.append("baseline_gp_unavailable")
    if not notes:
        notes_str = ""
    else:
        notes_str = ";".join(notes)

    def _fmt_opt(x: Optional[float]) -> Any:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        return float(x)

    return {
        "run_id": rid,
        "t_detect_s": "" if t_detect is None else float(t_detect),
        "protected_pkts": _fmt_opt(protected_pkts),
        "protected_bytes": _fmt_opt(protected_bytes),
        "cpu_mean_attack": _fmt_opt(cpu_mean),
        "cpu_area_attack": _fmt_opt(cpu_area),
        "cpu_cost_per_protected_pkt": _fmt_opt(cpu_cost_per_pkt),
        "cpu_cost_per_protected_byte": _fmt_opt(cpu_cost_per_byte),
        "biz_loss_area": _fmt_opt(biz_loss_area),
        "biz_loss_per_protected_pkt": _fmt_opt(biz_loss_per_pkt),
        "biz_loss_per_protected_byte": _fmt_opt(biz_loss_per_byte),
        "gp_baseline_bps": _fmt_opt(baseline_gp),
        "gp_fail_threshold_bps": _fmt_opt(gp_fail_th),
        "attack_window_s": "" if attack_window_s is None else float(attack_window_s),
        "notes": notes_str,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calculate defense cost efficiency (unit cost per protected traffic)")
    ap.add_argument("dirs", nargs="*", help="Run directories or globs (default auto-discover)")
    ap.add_argument(
        "--protected-source",
        default="effective",
        choices=["honeypot", "redirect", "effective"],
        help="Protected traffic definition (effective is cross-model comparable proxy)",
    )
    ap.add_argument("--baseline-steps", type=int, default=20, help="Baseline window before T_detect (in steps)")
    ap.add_argument("--gp-fail-ratio", type=float, default=0.5, help="baseline_goodput * ratio (used only if --use-biz-loss)")
    ap.add_argument("--use-biz-loss", action="store_true", help="Also compute biz loss area in attack window")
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
    for d in run_dirs:
        rows.append(_calc_defense_cost_for_run(d, args))

    out_csv = args.output_csv or os.path.join(PROJECT_ROOT, "logs", "artifacts", "defense_cost_runs.csv")
    out_json = args.output_json or os.path.join(PROJECT_ROOT, "logs", "artifacts", "defense_cost_runs.json")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    fieldnames = [
        "run_id",
        "t_detect_s",
        "protected_pkts",
        "protected_bytes",
        "cpu_mean_attack",
        "cpu_area_attack",
        "cpu_cost_per_protected_pkt",
        "cpu_cost_per_protected_byte",
        "biz_loss_area",
        "biz_loss_per_protected_pkt",
        "biz_loss_per_protected_byte",
        "gp_baseline_bps",
        "gp_fail_threshold_bps",
        "attack_window_s",
        "notes",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] defense cost csv -> {out_csv}")
    print(f"[OK] defense cost json -> {out_json}")
    print(f"[OK] runs={len(rows)}")


if __name__ == "__main__":
    main()

