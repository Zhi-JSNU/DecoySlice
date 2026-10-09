#!/usr/bin/env python3
"""Generate publication-ready ablation figures for DecoySlice."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ======================= Configuration =======================

MODEL_ORDER = [
    "DecoySlice",
    "w/o Decoy",
    "w/o Lagrangian",
    "w/o Recovery",
]

SHORT_LABELS = {
    "DecoySlice": "DecoySlice",
    "w/o Decoy": "w/o Decoy",
    "w/o Lagrangian": "w/o Lag.",
    "w/o Recovery": "w/o Rec.",
}

# Keep the same visual palette style as the reference plotting script.
COLORS = {
    "DecoySlice": "#3B6EA8",
    "w/o Decoy": "#6BAA75",
    "w/o Lagrangian": "#B95C5C",
    "w/o Recovery": "#8073AC",
}

BAR_EDGE_LW = 1.0
CAPSIZE = 25.0
ERR_KW = {
    "elinewidth": 3,
    "capthick": 3,
}


# ======================= Argument Parsing =======================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot DecoySlice ablation results from mean/std CSV."
    )
    parser.add_argument(
        "--wide",
        default="../results/paper_stats/decoyslice_ablation_comparison_mean_std.csv",
        help="Input CSV path with *_mean and *_std columns.",
    )
    parser.add_argument(
        "--out-dir",
        default="figures/paper_stats/decoyslice_ablation",
        help="Directory to save generated figures.",
    )
    return parser.parse_args()


# ======================= Matplotlib Style =======================

def configure_style() -> None:
    plt.rcParams.update({
        "font.size": 28,
        "axes.labelsize": 28,
        "axes.titlesize": 28,
        "xtick.labelsize": 28,
        "ytick.labelsize": 28,
        "legend.fontsize": 26,
        "axes.linewidth": 1.0,
        "lines.linewidth": 3.0,
        "lines.markersize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 600,
    })


# ======================= CSV Utilities =======================

def read_wide_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        columns = list(reader.fieldnames or [])

    if not rows:
        raise ValueError(f"No rows found in CSV: {path}")

    row_by_model = {r["model"]: r for r in rows}

    missing = [m for m in MODEL_ORDER if m not in row_by_model]
    if missing:
        raise ValueError(
            f"Missing models in CSV: {missing}. "
            f"Available models: {list(row_by_model.keys())}"
        )

    ordered_rows = [row_by_model[m] for m in MODEL_ORDER]
    return ordered_rows, columns


def as_float(row: Dict[str, str], col: str) -> float:
    val = row.get(col, "")
    if val is None or val == "":
        return np.nan
    return float(val)


def metric_values(
    rows: List[Dict[str, str]],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray]:
    mean_vals = np.array(
        [as_float(r, f"{metric}_mean") for r in rows],
        dtype=float,
    )
    std_vals = np.array(
        [as_float(r, f"{metric}_std") for r in rows],
        dtype=float,
    )
    std_vals = np.nan_to_num(std_vals, nan=0.0)
    return mean_vals, std_vals


# ======================= Figure Saving =======================

def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.03)

    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


# ======================= Plot Functions =======================

def plot_security_effectiveness(
    rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """Grouped bar chart for avg_I and max_I."""
    x = np.arange(len(MODEL_ORDER))
    width = 0.2

    avg, avg_std = metric_values(rows, "avg_I")
    peak, peak_std = metric_values(rows, "max_I")

    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.bar(
        x - width / 2,
        avg,
        width,
        yerr=avg_std,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        label="Avg. infection",
    )

    ax.bar(
        x + width / 2,
        peak,
        width,
        yerr=peak_std,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        hatch="/",
        label="Peak infection",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("Infection ratio")
    ax.set_ylim(0, 0.8)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, loc="upper right")

    save_figure(fig, out_dir, "ablation_security_effectiveness")


def plot_honeypot_packets(
    rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """Single bar chart for honeypot packet capture."""
    x = np.arange(len(MODEL_ORDER))

    vals, errs = metric_values(rows, "honeypot_pkts")

    # Keep unit readable, consistent with the reference script style.
    vals = vals * 1e-3
    errs = errs * 1e-3

    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.bar(
        x,
        vals,
        width=0.5,
        yerr=errs,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("Honeypot packets (k)")

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    save_figure(fig, out_dir, "ablation_honeypot_pkts")


def plot_app_goodput(
    rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """Single bar chart for application goodput."""
    x = np.arange(len(MODEL_ORDER))

    vals, errs = metric_values(rows, "app_goodput_bps_avg")

    # Convert bps to kbps.
    vals = vals * 1e-3
    errs = errs * 1e-3

    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.bar(
        x,
        vals,
        width=0.5,
        yerr=errs,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("App goodput (kbps)")

    # Goodput values are close. Tighten y-axis to make differences visible,
    # while preserving the same plot style.
    y_min = max(0.0, float(np.nanmin(vals - errs)) * 0.995)
    y_max = float(np.nanmax(vals + errs)) * 1.005
    ax.set_ylim(y_min, y_max)

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    save_figure(fig, out_dir, "ablation_app_goodput_bps_avg")


def plot_cpu_usage(
    rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """Single bar chart for CPU usage."""
    x = np.arange(len(MODEL_ORDER))

    vals, errs = metric_values(rows, "cpu_avg")
    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.bar(
        x,
        vals,
        width=0.5,
        yerr=errs,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("CPU usage")
    ax.set_ylim(0, max(0.12, float(np.nanmax(vals + errs)) * 1.15))

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    save_figure(fig, out_dir, "ablation_cpu_avg")


def plot_all_metrics_grouped(
    rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    """
    Optional normalized grouped bar chart for all five metrics.

    This figure is useful for a compact visual comparison, but the four
    separate figures above are more suitable for paper-quality reporting
    because the metrics have very different units.
    """
    metrics = [
        "avg_I",
        "max_I",
        "honeypot_pkts",
        "app_goodput_bps_avg",
        "cpu_avg",
    ]

    metric_labels = [
        "avg_I",
        "max_I",
        "honeypot_pkts",
        "app_goodput",
        "cpu_avg",
    ]

    means = []
    stds = []

    for metric in metrics:
        vals, errs = metric_values(rows, metric)

        # Normalize each metric by its max value for compact comparison.
        denom = np.nanmax(vals)
        if denom <= 0 or np.isnan(denom):
            denom = 1.0

        means.append(vals / denom)
        stds.append(errs / denom)

    means = np.array(means)
    stds = np.array(stds)

    x = np.arange(len(metrics))
    width = 0.16

    fig, ax = plt.subplots(figsize=(14, 8))

    for i, model in enumerate(MODEL_ORDER):
        ax.bar(
            x + (i - 1.5) * width,
            means[:, i],
            width,
            yerr=stds[:, i],
            color=COLORS[model],
            edgecolor="black",
            linewidth=BAR_EDGE_LW,
            capsize=CAPSIZE,
            error_kw=ERR_KW,
            label=SHORT_LABELS[model],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=0)
    ax.set_ylabel("Normalized value")
    ax.set_ylim(0, 1.2)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, loc="upper right", ncol=2)

    save_figure(fig, out_dir, "ablation_all_metrics_normalized")


# ======================= Main =======================

def main() -> int:
    args = parse_args()

    configure_style()

    rows, _ = read_wide_csv(Path(args.wide))
    out_dir = Path(args.out_dir)

    plot_security_effectiveness(rows, out_dir)
    plot_honeypot_packets(rows, out_dir)
    plot_app_goodput(rows, out_dir)
    plot_cpu_usage(rows, out_dir)

    # Optional compact figure. Comment this out if you only want paper-style
    # single-metric figures.
    plot_all_metrics_grouped(rows, out_dir)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())