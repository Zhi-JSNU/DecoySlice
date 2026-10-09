#!/usr/bin/env python3
"""Build final paper statistics tables from selected pipeline summary runs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_RUN_IDS = [
    "pipeline-real-20260424-224420",
    "pipeline-real-20260424-225529",
    "pipeline-real-20260424-230422",
    "pipeline-real-20260424-231317",
    "pipeline-real-20260424-232233",
    "pipeline-real-20260424-233255",
    "pipeline-real-20260424-234211",
    "pipeline-real-20260424-235325",
    "pipeline-real-20260425-000217",
    "pipeline-real-20260425-001109",
    "pipeline-real-20260425-002024",
    "pipeline-real-20260425-003025",
    "pipeline-real-20260425-003942",
    "pipeline-real-20260425-005112",
    "pipeline-real-20260425-010007",
    "pipeline-real-20260425-010902",
    "pipeline-real-20260425-011818",
    "pipeline-real-20260425-012834",
]

METRICS = [
    "avg_I",
    "max_I",
    "honeypot_pkts",
    "honeypot_bytes",
    "biz_goodput_bps_avg",
    "app_goodput_bps_avg",
    "biz_rtt_p95_ms_avg",
    "app_rtt_p95_ms_avg",
    "Cmec_avg",
    "cpu_avg",
    "cpu_cost_per_protected_byte",
    "biz_goodput_drop_ratio_mean",
]

MODEL_ORDER = [
    ("paper", "DecoySlice"),
    ("static_honeypot", "Static Honeypot"),
    ("elastic_slice", "Elastic Slice"),
    ("threshold_limiting", "Threshold Limiting"),
    ("aads_nondecoy", "AADS Non-decoy"),
    ("mpc_predictive", "MPC Predictive"),
]

MODEL_DISPLAY_BY_KEY = dict(MODEL_ORDER)
MODEL_SORT = {display: idx for idx, (_, display) in enumerate(MODEL_ORDER)}

ABLATION_ALIASES = {
    "paper": "paper",
    "decoyslice": "paper",
    "static_honeypot": "static_honeypot",
    "elastic_slice": "elastic_slice",
    "threshold_limiting": "threshold_limiting",
    "aads_nondecoy": "aads_nondecoy",
    "mpc_predictive": "mpc_predictive",
}

VARIANT_HINTS = [
    ("paper", "paper"),
    ("static_honeypot", "static_honeypot"),
    ("elastic_slice", "elastic_slice"),
    ("threshold_limiting", "threshold_limiting"),
    ("aads_nondecoy", "aads_nondecoy"),
    ("mpc_predictive", "mpc_predictive"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mean/std/count/95CI tables for selected paper runs."
    )
    parser.add_argument(
        "--input",
        default="logs/artifacts/summary_runs.csv",
        help="Input summary_runs.csv path.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/paper_stats",
        help="Directory for output CSV/Markdown files.",
    )
    parser.add_argument(
        "--run-ids-file",
        help="Optional newline-delimited run id file. Defaults to the embedded recovery no-interval run set.",
    )
    return parser.parse_args()


def load_run_ids(path: Optional[str]) -> List[str]:
    if not path:
        return list(DEFAULT_RUN_IDS)
    run_ids = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            value = line.strip()
            if value and not value.startswith("#"):
                run_ids.append(value)
    return run_ids


def read_rows(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def normalize_model(row: Dict[str, str]) -> Tuple[str, str]:
    ablation = (row.get("ablation") or "").strip().lower()
    if ablation in ABLATION_ALIASES:
        key = ABLATION_ALIASES[ablation]
        return key, MODEL_DISPLAY_BY_KEY[key]

    variant = (row.get("pipeline_variant") or "").strip().lower()
    for hint, key in VARIANT_HINTS:
        if hint in variant:
            return key, MODEL_DISPLAY_BY_KEY[key]

    label = ablation or variant or "unknown"
    return label, label


def parse_float(value: str) -> Optional[float]:
    text = (value or "").strip()
    if text == "":
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if math.isnan(parsed):
        return None
    return parsed


def is_truthy_flag(value: str) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "y"}


def format_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return format(value, ".12g")


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_ids = load_run_ids(args.run_ids_file)
    wanted = set(run_ids)
    rows, columns = read_rows(str(input_path))
    selected = [row for row in rows if row.get("run_id") in wanted]
    selected_by_id = {row.get("run_id"): row for row in selected}
    missing_run_ids = [run_id for run_id in run_ids if run_id not in selected_by_id]

    missing_columns = [metric for metric in METRICS if metric not in columns]
    model_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    model_key_by_display: Dict[str, str] = {}
    unknown_model_rows = []

    for row in selected:
        key, display = normalize_model(row)
        row["_model_key"] = key
        row["_model_display"] = display
        model_rows[display].append(row)
        model_key_by_display[display] = key
        if display not in MODEL_SORT:
            unknown_model_rows.append(row)

    invalid_rows = [
        row
        for row in selected
        if is_truthy_flag(row.get("invalid_run_flag", ""))
        or (row.get("invalid_reason") or "").strip()
    ]

    missing_metric_cells = []
    for row in selected:
        for metric in METRICS:
            if metric not in row or parse_float(row.get(metric, "")) is None:
                missing_metric_cells.append(
                    {
                        "run_id": row.get("run_id", ""),
                        "model": row.get("_model_display", ""),
                        "metric": metric,
                        "raw_value": row.get(metric, ""),
                    }
                )

    stats_by_model: Dict[str, Dict[str, Dict[str, Optional[float]]]] = defaultdict(dict)
    for display, rows_for_model in model_rows.items():
        for metric in METRICS:
            values = [
                parsed
                for parsed in (parse_float(row.get(metric, "")) for row in rows_for_model)
                if parsed is not None
            ]
            count = len(values)
            metric_mean = mean(values) if values else None
            metric_std = stdev(values) if count >= 2 else None
            metric_ci95 = (
                1.96 * metric_std / math.sqrt(count)
                if metric_std is not None and count >= 2
                else None
            )
            stats_by_model[display][metric] = {
                "mean": metric_mean,
                "std": metric_std,
                "count": float(count),
                "ci95": metric_ci95,
            }

    ordered_models = [
        display
        for _, display in MODEL_ORDER
        if display in model_rows
    ] + sorted(
        [display for display in model_rows if display not in MODEL_SORT]
    )

    wide_headers = ["model", "run_count"]
    for metric in METRICS:
        wide_headers.extend(
            [f"{metric}_mean", f"{metric}_std", f"{metric}_count", f"{metric}_ci95"]
        )
    wide_rows = []
    for display in ordered_models:
        out = {"model": display, "run_count": str(len(model_rows[display]))}
        for metric in METRICS:
            metric_stats = stats_by_model[display][metric]
            out[f"{metric}_mean"] = format_float(metric_stats["mean"])
            out[f"{metric}_std"] = format_float(metric_stats["std"])
            out[f"{metric}_count"] = str(int(metric_stats["count"] or 0))
            out[f"{metric}_ci95"] = format_float(metric_stats["ci95"])
        wide_rows.append(out)

    long_headers = ["model", "metric", "mean", "std", "count", "ci95"]
    long_rows = []
    for display in ordered_models:
        for metric in METRICS:
            metric_stats = stats_by_model[display][metric]
            long_rows.append(
                {
                    "model": display,
                    "metric": metric,
                    "mean": format_float(metric_stats["mean"]),
                    "std": format_float(metric_stats["std"]),
                    "count": str(int(metric_stats["count"] or 0)),
                    "ci95": format_float(metric_stats["ci95"]),
                }
            )

    wide_path = output_dir / "paper_results_mean_std_wide.csv"
    long_path = output_dir / "paper_results_mean_std_long.csv"
    md_path = output_dir / "paper_results_mean_std.md"
    quality_path = output_dir / "paper_results_quality_report.txt"

    with open(wide_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=wide_headers)
        writer.writeheader()
        writer.writerows(wide_rows)

    with open(long_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=long_headers)
        writer.writeheader()
        writer.writerows(long_rows)

    md_lines = [
        "# Paper Results Mean/Std/95CI",
        "",
        f"Input: `{input_path}`",
        f"Selected runs: {len(selected)} / {len(run_ids)}",
        "",
        "## Model Run Counts",
        "",
        markdown_table(
            ["model", "run_count"],
            [[display, str(len(model_rows[display]))] for display in ordered_models],
        ).rstrip(),
        "",
        "## Wide Preview",
        "",
        markdown_table(
            wide_headers,
            [[row.get(header, "") for header in wide_headers] for row in wide_rows],
        ).rstrip(),
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    counts = Counter(row.get("_model_display", "") for row in selected)
    quality_lines = [
        f"Input CSV: {input_path}",
        f"Target run ids: {len(run_ids)}",
        f"Selected target runs: {len(selected)}",
        f"Missing run ids: {', '.join(missing_run_ids) if missing_run_ids else 'none'}",
        "Model run counts:",
    ]
    for _, display in MODEL_ORDER:
        quality_lines.append(f"  {display}: {counts.get(display, 0)}")
    for display in sorted(k for k in counts if k not in MODEL_SORT):
        quality_lines.append(f"  {display}: {counts[display]}")
    quality_lines.extend(
        [
            f"Invalid rows: {len(invalid_rows)}",
            "Invalid row details:",
        ]
    )
    if invalid_rows:
        for row in invalid_rows:
            quality_lines.append(
                "  "
                + ", ".join(
                    [
                        f"run_id={row.get('run_id', '')}",
                        f"model={row.get('_model_display', '')}",
                        f"invalid_run_flag={row.get('invalid_run_flag', '')}",
                        f"invalid_reason={row.get('invalid_reason', '')}",
                    ]
                )
            )
    else:
        quality_lines.append("  none")
    quality_lines.extend(
        [
            f"Missing core metric columns: {', '.join(missing_columns) if missing_columns else 'none'}",
            f"Missing/non-numeric metric cells: {len(missing_metric_cells)}",
        ]
    )
    if missing_metric_cells:
        for item in missing_metric_cells:
            quality_lines.append(
                "  "
                + ", ".join(
                    [
                        f"run_id={item['run_id']}",
                        f"model={item['model']}",
                        f"metric={item['metric']}",
                        f"raw_value={item['raw_value']}",
                    ]
                )
            )
    else:
        quality_lines.append("  none")
    if unknown_model_rows:
        quality_lines.append(f"Unknown model rows: {len(unknown_model_rows)}")
        for row in unknown_model_rows:
            quality_lines.append(
                f"  run_id={row.get('run_id', '')}, ablation={row.get('ablation', '')}, "
                f"pipeline_variant={row.get('pipeline_variant', '')}"
            )
    else:
        quality_lines.append("Unknown model rows: none")

    with open(quality_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(quality_lines) + "\n")

    print("\n".join(quality_lines))
    print(f"Wide CSV: {wide_path}")
    print(f"Long CSV: {long_path}")
    print(f"Markdown: {md_path}")
    print(f"Quality report: {quality_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
