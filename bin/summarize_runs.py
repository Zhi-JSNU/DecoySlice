#!/usr/bin/env python3
"""Summarize multiple online pipeline runs into a single CSV for paper/comparison use.

Usage:
    # Auto-discover all pipeline-real-* directories:
    python3 bin/summarize_runs.py

    # Specify directories manually:
    python3 bin/summarize_runs.py logs/artifacts/pipeline-real-20260321-* 

    # Custom output path:
    python3 bin/summarize_runs.py -o results/summary.csv
"""
from __future__ import annotations

import os
import sys
import csv
import json
import glob
import argparse
from typing import List, Dict, Any, Iterable, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

_MISSING = object()


def get_nested(d: Dict[str, Any], path: Sequence[str], default: Any = "") -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def get_first_present(
    d: Dict[str, Any],
    paths: Iterable[Sequence[str]],
    default: Any = "",
) -> Any:
    for path in paths:
        val = get_nested(d, path, default=_MISSING)
        if val is not _MISSING:
            return val
    return default


SUMMARY_FIELDS: List[Tuple[str, List[Tuple[str, ...]]]] = [
    # 1) run metadata
    ("run_id", [("run_id",)]),
    ("timestamp", [("timestamp",)]),
    ("ablation", [("ablation",)]),
    ("pipeline_variant", [("pipeline_variant",)]),
    ("online_enable", [("online_enable",)]),
    ("freeze_actor_online", [("freeze_actor_online",)]),
    ("stable_online_default", [("stable_online_default",)]),
    ("steps", [("steps",)]),
    ("step_sec", [("step_sec",)]),
    ("T_total", [("T_total",)]),
    # 2) defense / infection / resource summary
    ("Cmec_avg", [("Cmec_avg",)]),
    ("avg_I", [("avg_I",), ("estimated_summary", "avg_I")]),
    ("max_I", [("max_I",), ("estimated_summary", "max_I")]),
    ("B_avg", [("B_avg",)]),
    ("A_pct", [("A_pct",)]),
    ("Qmax", [("Qmax",)]),
    ("avg_alpha", [("estimated_summary", "avg_alpha")]),
    ("avg_Lbw", [("estimated_summary", "avg_Lbw")]),
    # 3) honeypot summary
    ("honeypot_pkts", [("honeypot_pkts",)]),
    ("honeypot_bytes", [("honeypot_bytes",)]),
    ("honeypot_pkts_total", [("measured_summary", "honeypot_pkts_total")]),
    ("honeypot_bytes_total", [("measured_summary", "honeypot_bytes_total")]),
    # 4) measured biz metrics
    ("cpu_avg", [("measured_summary", "cpu_avg")]),
    ("bw_avg", [("measured_summary", "bw_avg")]),
    ("sess_avg", [("measured_summary", "sess_avg")]),
    ("atk_pps_avg", [("measured_summary", "atk_pps_avg")]),
    ("biz_success_rate_avg", [("measured_summary", "biz_success_rate_avg")]),
    ("biz_delivery_ratio_avg", [("measured_summary", "biz_delivery_ratio_avg")]),
    ("biz_goodput_bps_avg", [("measured_summary", "biz_goodput_bps_avg")]),
    ("biz_rtt_samples_avg", [("measured_summary", "biz_rtt_samples_avg")]),
    ("biz_rtt_p50_ms_avg", [("measured_summary", "biz_rtt_p50_ms_avg")]),
    ("biz_rtt_p95_ms_avg", [("measured_summary", "biz_rtt_p95_ms_avg")]),
    # 5) measured app metrics
    ("app_success_rate_avg", [("measured_summary", "app_success_rate_avg")]),
    ("app_delivery_ratio_avg", [("measured_summary", "app_delivery_ratio_avg")]),
    ("app_goodput_bps_avg", [("measured_summary", "app_goodput_bps_avg")]),
    ("app_rtt_samples_avg", [("measured_summary", "app_rtt_samples_avg")]),
    ("app_rtt_p50_ms_avg", [("measured_summary", "app_rtt_p50_ms_avg")]),
    ("app_rtt_p95_ms_avg", [("measured_summary", "app_rtt_p95_ms_avg")]),
    # 6) postproc / quality metrics
    ("service_outage_prob_attack", [("service_outage_prob_attack",)]),
    ("cpu_cost_per_protected_byte", [("cpu_cost_per_protected_byte",)]),
    ("biz_goodput_drop_ratio_mean", [("biz_goodput_drop_ratio_mean",)]),
    ("invalid_run_flag", [("invalid_run_flag",)]),
    ("invalid_reason", [("invalid_reason",)]),
    ("postproc_notes", [("postproc_notes",)]),
]

COLUMNS = [name for name, _ in SUMMARY_FIELDS]


def _load_metrics(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _discover_dirs(artifact_root: str) -> List[str]:
    pattern = os.path.join(artifact_root, "pipeline-real-*")
    return sorted(glob.glob(pattern))


def _run_id_from_dir(d: str) -> str:
    return os.path.basename(d.rstrip("/"))


def _build_row(metrics: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    for name, paths in SUMMARY_FIELDS:
        row[name] = get_first_present(metrics, paths, default="")
    return row


def main():
    ap = argparse.ArgumentParser(description="Summarize online pipeline runs")
    ap.add_argument("dirs", nargs="*", help="Run directories (auto-discover if omitted)")
    ap.add_argument("-o", "--output", default=None, help="Output CSV path (default: stdout + file)")
    args = ap.parse_args()

    if args.dirs:
        dirs = []
        for d in args.dirs:
            if os.path.isdir(d):
                dirs.append(d)
            else:
                dirs.extend(sorted(glob.glob(d)))
    else:
        artifact_root = os.path.join(PROJECT_ROOT, "logs", "artifacts")
        dirs = _discover_dirs(artifact_root)

    if not dirs:
        print("No run directories found.", file=sys.stderr)
        sys.exit(1)

    rows: List[Dict[str, Any]] = []
    for d in dirs:
        mf = os.path.join(d, "paper_core_metrics.json")
        if not os.path.isfile(mf):
            print(f"[SKIP] {d}  (no paper_core_metrics.json)", file=sys.stderr)
            continue

        m = _load_metrics(mf)
        if "run_id" not in m:
            m["run_id"] = _run_id_from_dir(d)
        if "timestamp" not in m:
            m["timestamp"] = ""

        row = _build_row(m)
        rows.append(row)

    if not rows:
        print("No valid runs found.", file=sys.stderr)
        sys.exit(1)

    out_path = args.output
    if out_path is None:
        out_path = os.path.join(PROJECT_ROOT, "logs", "artifacts", "summary_runs.csv")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'='*70}")
    print(f"  Summarized {len(rows)} runs -> {out_path}")
    print(f"{'='*70}\n")

    col_widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in COLUMNS}
    header = " | ".join(c.ljust(col_widths[c]) for c in COLUMNS)
    print(header)
    print("-+-".join("-" * col_widths[c] for c in COLUMNS))
    for r in rows:
        line = " | ".join(str(r.get(c, "")).ljust(col_widths[c]) for c in COLUMNS)
        print(line)
    print()


if __name__ == "__main__":
    main()
