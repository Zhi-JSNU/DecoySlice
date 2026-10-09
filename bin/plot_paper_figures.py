#!/usr/bin/env python3
"""Generate publication-ready paper figures from final multi-run statistics as single large plots."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# ======================= Configuration =======================
MODEL_ORDER = [
    "DecoySlice",
    "Static Honeypot",
    "Elastic Slice",
    "Threshold Limiting",
    "AADS Non-decoy",
    "MPC Predictive",
]

SHORT_LABELS = {
    "DecoySlice": "decoySlice",
    "Static Honeypot": "static",
    "Elastic Slice": "elastic",
    "Threshold Limiting": "threshold",
    "AADS Non-decoy": "aads",
    "MPC Predictive": "mpc",
}

COLORS = {
    "DecoySlice": "#3B6EA8",
    "Static Honeypot": "#6BAA75",
    "Elastic Slice": "#B95C5C",
    "Threshold Limiting": "#8073AC",
    "AADS Non-decoy": "#C8A951",
    "MPC Predictive": "#64A6BD",
}

BAR_EDGE_LW = 1.0
CAPSIZE = 18.0
ERR_KW = {"elinewidth": 3.5, "capthick": 3.5}

# ======================= Argument Parsing =======================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot paper figures from CSV stats.")
    parser.add_argument("--wide", default="../results/paper_stats/paper_results_mean_std_wide.csv")
    parser.add_argument("--long", default="../results/paper_stats/paper_results_mean_std_long.csv")
    parser.add_argument("--out-dir", default="figures/paper_stats")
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
    return rows, columns

def as_float(row: Dict[str, str], col: str) -> float:
    val = row.get(col, "")
    return float(val) if val else np.nan

def metric_values(rows: List[Dict[str, str]], metric: str) -> Tuple[np.ndarray, np.ndarray]:
    mean_vals = np.array([as_float(r, f"{metric}_mean") for r in rows], dtype=float)
    std_vals = np.array([as_float(r, f"{metric}_std") for r in rows], dtype=float)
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
    print(f"Saved: {pdf_path} and {png_path}")

# ======================= Plot Functions (Single Large Plots) =======================

def plot_security_effectiveness(rows: List[Dict[str, str]], out_dir: Path) -> None:
    x = np.arange(len(MODEL_ORDER))
    width = 0.35
    avg, avg_std = metric_values(rows, "avg_I")
    peak, peak_std = metric_values(rows, "max_I")
    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.bar(x - width/2, avg, width, yerr=avg_std, color=colors,
           edgecolor="black", linewidth=BAR_EDGE_LW, capsize=CAPSIZE, error_kw=ERR_KW, label="avg_I")
    ax.bar(x + width/2, peak, width, yerr=peak_std, color=colors,
           edgecolor="black", linewidth=BAR_EDGE_LW, capsize=CAPSIZE, error_kw=ERR_KW, hatch="/", label="max_I")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("Compromised-state ratio")
    ax.set_ylim(0, 0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, out_dir, "security_effectiveness")


def plot_honeypot_capture(rows: List[Dict[str, str]], out_dir: Path) -> None:
    x = np.arange(len(MODEL_ORDER))
    pkt_vals, pkt_errs = metric_values(rows, "honeypot_pkts")
    byte_vals, byte_errs = metric_values(rows, "honeypot_bytes")
    pkt_vals *= 1e-3
    pkt_errs *= 1e-3
    byte_vals *= 1e-3
    byte_errs *= 1e-3
    colors = [COLORS[m] for m in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax2 = ax.twinx()
    ax.bar(x, pkt_vals, width=0.3, yerr=pkt_errs, color=colors,
           edgecolor="black", linewidth=BAR_EDGE_LW, capsize=CAPSIZE, error_kw=ERR_KW, label="Packets")
    ax2.errorbar(x, byte_vals, yerr=byte_errs, color="red", marker="o", markersize=12,
                 markerfacecolor="white", markeredgecolor="red", linewidth=2.0, elinewidth=1.2,
                 capsize=CAPSIZE, capthick=1.2, label="Bytes")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
    ax.set_ylabel("Packets (k)")
    ax2.set_ylabel("Bytes (k)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.grid(False)
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, out_dir, "honeypot_capture")


def plot_service_performance(rows: List[Dict[str, str]], out_dir: Path) -> None:
    metrics = ["biz_goodput_bps_avg", "app_goodput_bps_avg", "biz_rtt_p95_ms_avg", "app_rtt_p95_ms_avg"]
    labels = ["biz_goodput (kbps)", "app_goodput (kbps)", "Biz RTT p95 (ms)", "App RTT p95 (ms)"]

    for metric, label in zip(metrics, labels):
        vals, errs = metric_values(rows, metric)
        scale = 1e-3 if "goodput" in metric else 1.0
        vals *= scale
        errs *= scale
        x = np.arange(len(MODEL_ORDER))
        colors = [COLORS[m] for m in MODEL_ORDER]

        fig, ax = plt.subplots(figsize=(14, 8))

        width = 0.5 if metric == "app_goodput_bps_avg" else 0.5
        ax.bar(x, vals, width=width, yerr=errs, color=colors, edgecolor="black",
               linewidth=BAR_EDGE_LW, capsize=CAPSIZE, error_kw=ERR_KW)

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
        ax.set_ylabel(label)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        save_figure(fig, out_dir, metric)


def plot_resource_cost(rows: List[Dict[str, str]], out_dir: Path) -> None:
    metrics = ["cpu_avg", "cpu_cost_per_protected_byte"]
    labels = ["CPU usage", r"CPU cost / byte ($\times 10^{-6}$)"]
    scales = [1.0, 1e6]

    for metric, label, scale in zip(metrics, labels, scales):
        vals, errs = metric_values(rows, metric)
        vals *= scale
        errs *= scale
        x = np.arange(len(MODEL_ORDER))
        colors = [COLORS[m] for m in MODEL_ORDER]

        fig, ax = plt.subplots(figsize=(14, 8))
        ax.bar(x, vals, yerr=errs, color=colors, edgecolor="black",
               linewidth=BAR_EDGE_LW, capsize=CAPSIZE, error_kw=ERR_KW)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS[m] for m in MODEL_ORDER], rotation=0)
        ax.set_ylabel(label)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        save_figure(fig, out_dir, metric)


def plot_security_performance_tradeoff(rows: List[Dict[str, str]], out_dir: Path) -> None:
    x_vals, _ = metric_values(rows, "app_rtt_p95_ms_avg")
    y_vals, _ = metric_values(rows, "avg_I")
    fig, ax = plt.subplots(figsize=(14, 8))
    for i, model in enumerate(MODEL_ORDER):
        marker = "*" if model == "DecoySlice" else "o"
        size = 120 if model == "DecoySlice" else 80
        ax.scatter(x_vals[i], y_vals[i], s=size, marker=marker, color=COLORS[model],
                   edgecolor="black", linewidth=1.2, zorder=3)
        ax.text(x_vals[i]+1, y_vals[i]+0.01, SHORT_LABELS[model], fontsize=24)
    ax.set_xlabel("App RTT p95 (ms)")
    ax.set_ylabel("Avg. infection ratio")
    ax.grid(True, linestyle="--", alpha=0.3)
    save_figure(fig, out_dir, "security_performance_tradeoff")


# ======================= Main =======================
def main() -> int:
    args = parse_args()
    configure_style()
    rows, _ = read_wide_csv(Path(args.wide))

    plot_security_effectiveness(rows, Path(args.out_dir))
    plot_honeypot_capture(rows, Path(args.out_dir))
    plot_service_performance(rows, Path(args.out_dir))
    plot_resource_cost(rows, Path(args.out_dir))
    plot_security_performance_tradeoff(rows, Path(args.out_dir))

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())