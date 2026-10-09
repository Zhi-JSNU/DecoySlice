#!/usr/bin/env python3
"""Generate publication-ready paper figures from final multi-run statistics."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


MODEL_ORDER = [
    "DecoySlice",
    "Static Honeypot",
    "Elastic Slice",
    "Threshold Limiting",
    "AADS Non-decoy",
    "MPC Predictive",
]

SHORT_LABELS = {
    "DecoySlice": "paper",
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

FIG_METRICS = {
    "fig17": ["avg_I", "max_I"],
    "fig18": ["honeypot_pkts", "honeypot_bytes"],
    "fig19": [
        "biz_goodput_bps_avg",
        "app_goodput_bps_avg",
        "biz_rtt_p95_ms_avg",
        "app_rtt_p95_ms_avg",
    ],
    "fig20": ["cpu_avg", "cpu_cost_per_protected_byte"],
    "fig21": ["app_rtt_p95_ms_avg", "avg_I"],
}

BAR_EDGE_LW = 0.35
ERR_KW = {"elinewidth": 0.8, "capthick": 0.8}
CAPSIZE = 2.7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot paper figures from paper_results_mean_std_wide.csv."
    )
    parser.add_argument(
        "--wide",
        default="results/paper_stats/paper_results_mean_std_wide.csv",
        help="Wide statistics CSV produced by bin/make_paper_stats.py.",
    )
    parser.add_argument(
        "--long",
        default="results/paper_stats/paper_results_mean_std_long.csv",
        help="Long statistics CSV. Checked for existence; wide CSV is used for plotting.",
    )
    parser.add_argument(
        "--out-dir",
        default="figures/paper_stats",
        help="Output directory for PDF/PNG figures and LaTeX snippets.",
    )
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def read_wide_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    return rows, columns


def require_inputs(wide: Path, long: Path) -> None:
    if not wide.exists():
        raise FileNotFoundError(f"Wide input CSV not found: {wide}")
    if not long.exists():
        raise FileNotFoundError(f"Long input CSV not found: {long}")


def validate(rows: List[Dict[str, str]], columns: Sequence[str]) -> None:
    models = [row.get("model", "") for row in rows]
    missing_models = [model for model in MODEL_ORDER if model not in models]
    extra_models = [model for model in models if model not in MODEL_ORDER]
    if missing_models:
        raise ValueError(f"Missing required models: {', '.join(missing_models)}")
    if extra_models:
        raise ValueError(f"Unexpected models in wide CSV: {', '.join(extra_models)}")

    needed = sorted({metric for metrics in FIG_METRICS.values() for metric in metrics})
    missing_cols = []
    for metric in needed:
        for suffix in ("mean", "std"):
            col = f"{metric}_{suffix}"
            if col not in columns:
                missing_cols.append(col)
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")


def ordered_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    by_model = {row["model"]: row for row in rows}
    return [by_model[model] for model in MODEL_ORDER]


def as_float(row: Dict[str, str], col: str) -> float:
    value = row.get(col, "")
    if value == "":
        return np.nan
    return float(value)


def metric_values(rows: List[Dict[str, str]], metric: str) -> Tuple[np.ndarray, np.ndarray]:
    mean_vals = np.array([as_float(row, f"{metric}_mean") for row in rows], dtype=float)
    std_vals = np.array([as_float(row, f"{metric}_std") for row in rows], dtype=float)
    std_vals = np.nan_to_num(std_vals, nan=0.0)
    return mean_vals, std_vals


def metric_ylim(
    rows: List[Dict[str, str]],
    metric: str,
    scale: float = 1.0,
    lower_zero: bool = True,
    pad_frac: float = 0.12,
) -> Tuple[float, float]:
    vals, errs = metric_values(rows, metric)
    low = float(np.nanmin((vals - errs) * scale))
    high = float(np.nanmax((vals + errs) * scale))
    span = max(high - low, abs(high) * 0.05, 1e-9)
    bottom = 0.0 if lower_zero else low - span * pad_frac
    return bottom, high + span * pad_frac


def finish_axis(ax: plt.Axes, y_grid: bool = True) -> None:
    if y_grid:
        ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.25)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    ax.tick_params(width=0.6, length=2.5)


def set_model_ticks(ax: plt.Axes, x: np.ndarray, rotation: int = 25) -> None:
    ax.set_xticks(x)
    ax.set_xticklabels(
        [SHORT_LABELS[model] for model in MODEL_ORDER],
        rotation=rotation,
        ha="right" if rotation else "center",
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    return pdf_path, png_path


def plot_security_effectiveness(rows: List[Dict[str, str]], out_dir: Path) -> Tuple[Path, Path]:
    x = np.arange(len(MODEL_ORDER))
    width = 0.32
    avg, avg_std = metric_values(rows, "avg_I")
    peak, peak_std = metric_values(rows, "max_I")
    colors = [COLORS[model] for model in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(3.45, 2.45))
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
        hatch="/",
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        label="Peak infection",
    )
    ax.set_ylabel("Infection ratio")
    ax.set_ylim(0, 0.80)
    set_model_ticks(ax, x, rotation=25)
    finish_axis(ax)
    ax.legend(
        handles=[
            Patch(facecolor="#7f7f7f", edgecolor="black", label="Avg. infection"),
            Patch(facecolor="#7f7f7f", edgecolor="black", hatch="/", label="Peak infection"),
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        handlelength=1.45,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    return save_figure(fig, out_dir, "security_effectiveness")


def bar_subplot(
    ax: plt.Axes,
    rows: List[Dict[str, str]],
    metric: str,
    ylabel: str,
    scale: float = 1.0,
    rotation: int = 25,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    x = np.arange(len(MODEL_ORDER))
    vals, errs = metric_values(rows, metric)
    vals = vals * scale
    errs = errs * scale
    colors = [COLORS[model] for model in MODEL_ORDER]
    ax.bar(
        x,
        vals,
        yerr=errs,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
    )
    ax.set_ylabel(ylabel)
    set_model_ticks(ax, x, rotation=rotation)
    if ylim:
        ax.set_ylim(*ylim)
    finish_axis(ax)


def plot_honeypot_capture(rows: List[Dict[str, str]], out_dir: Path) -> Tuple[Path, Path]:
    x = np.arange(len(MODEL_ORDER))
    pkt_vals, pkt_errs = metric_values(rows, "honeypot_pkts")
    byte_vals, byte_errs = metric_values(rows, "honeypot_bytes")
    pkt_vals = pkt_vals * 1e-3
    pkt_errs = pkt_errs * 1e-3
    byte_vals = byte_vals * 1e-3
    byte_errs = byte_errs * 1e-3
    colors = [COLORS[model] for model in MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    ax2 = ax.twinx()
    bars = ax.bar(
        x,
        pkt_vals,
        width=0.52,
        yerr=pkt_errs,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        label="packets",
        zorder=2,
    )
    line = ax2.errorbar(
        x,
        byte_vals,
        yerr=byte_errs,
        color="#4a4a4a",
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor="#4a4a4a",
        linewidth=1.2,
        elinewidth=0.8,
        capsize=CAPSIZE,
        capthick=0.8,
        label="bytes",
        zorder=3,
    )

    ax.set_ylabel("Packets (k)", color="#2f2f2f")
    ax2.set_ylabel("Bytes (k)", color="#4a4a4a")
    ax.tick_params(axis="y", colors="#2f2f2f")
    ax2.tick_params(axis="y", colors="#4a4a4a", width=0.6, length=2.5, labelsize=6)
    ax2.spines["right"].set_color("#4a4a4a")
    ax2.spines["right"].set_linewidth(0.6)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))

    set_model_ticks(ax, x, rotation=25)
    ax.set_ylim(0, max(pkt_vals + pkt_errs) * 1.18 if np.any(pkt_vals) else 1)
    ax2.set_ylim(0, max(byte_vals + byte_errs) * 1.18 if np.any(byte_vals) else 1)
    finish_axis(ax)
    ax2.grid(False)
    ax.legend(
        [bars, line.lines[0]],
        ["packets", "bytes"],
        frameon=False,
        loc="upper right",
        handlelength=1.35,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    fig.tight_layout()
    return save_figure(fig, out_dir, "honeypot_capture")


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.01,
        1.02,
        label,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7,
        clip_on=False,
    )


def plot_service_performance(rows: List[Dict[str, str]], out_dir: Path) -> Tuple[Path, Path]:
    x = np.arange(len(MODEL_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55))
    bar_subplot(
        axes[0],
        rows,
        "biz_goodput_bps_avg",
        "Biz goodput (kbps)",
        scale=1e-3,
        rotation=25,
        ylim=metric_ylim(rows, "biz_goodput_bps_avg", scale=1e-3, lower_zero=False),
    )
    bar_subplot(
        axes[1],
        rows,
        "app_goodput_bps_avg",
        "App goodput (kbps)",
        scale=1e-3,
        rotation=25,
        ylim=metric_ylim(rows, "app_goodput_bps_avg", scale=1e-3, lower_zero=False),
    )

    width = 0.32
    biz, biz_err = metric_values(rows, "biz_rtt_p95_ms_avg")
    app, app_err = metric_values(rows, "app_rtt_p95_ms_avg")
    colors = [COLORS[model] for model in MODEL_ORDER]
    axes[2].bar(
        x - width / 2,
        biz,
        width,
        yerr=biz_err,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        label="Biz RTT",
    )
    axes[2].bar(
        x + width / 2,
        app,
        width,
        yerr=app_err,
        color=colors,
        edgecolor="black",
        linewidth=BAR_EDGE_LW,
        hatch="/",
        alpha=0.72,
        capsize=CAPSIZE,
        error_kw=ERR_KW,
        label="App RTT",
    )
    axes[2].set_ylabel("RTT p95 (ms)")
    axes[2].set_ylim(0, max(app + app_err) * 1.14)
    set_model_ticks(axes[2], x, rotation=25)
    finish_axis(axes[2])
    axes[2].legend(
        handles=[
            Patch(facecolor="#8f8f8f", edgecolor="black", label="Biz RTT"),
            Patch(facecolor="#8f8f8f", edgecolor="black", hatch="/", alpha=0.72, label="App RTT"),
        ],
        frameon=False,
        loc="upper right",
        handlelength=1.35,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    for label, ax in zip(["(a)", "(b)", "(c)"], axes):
        add_panel_label(ax, label)
    fig.tight_layout(w_pad=1.45)
    return save_figure(fig, out_dir, "service_performance")


def plot_resource_cost(rows: List[Dict[str, str]], out_dir: Path) -> Tuple[Path, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.45))
    bar_subplot(axes[0], rows, "cpu_avg", "CPU usage", ylim=metric_ylim(rows, "cpu_avg"))
    bar_subplot(
        axes[1],
        rows,
        "cpu_cost_per_protected_byte",
        r"CPU cost / byte ($\times 10^{-6}$)",
        scale=1e6,
        ylim=metric_ylim(rows, "cpu_cost_per_protected_byte", scale=1e6),
    )
    for label, ax in zip(["(a)", "(b)"], axes):
        add_panel_label(ax, label)
    fig.tight_layout(w_pad=1.25)
    return save_figure(fig, out_dir, "resource_cost")


def plot_security_performance_tradeoff(rows: List[Dict[str, str]], out_dir: Path) -> Tuple[Path, Path]:
    x_vals, _ = metric_values(rows, "app_rtt_p95_ms_avg")
    y_vals, _ = metric_values(rows, "avg_I")

    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    for i, model in enumerate(MODEL_ORDER):
        marker = "*" if model == "DecoySlice" else "o"
        size = 92 if model == "DecoySlice" else 50
        ax.scatter(
            x_vals[i],
            y_vals[i],
            s=size,
            marker=marker,
            color=COLORS[model],
            edgecolor="black",
            linewidth=0.45,
            zorder=3,
        )

    offsets = {
        "DecoySlice": (0, 14),
        "Static Honeypot": (4, 4),
        "Elastic Slice": (6, -14),
        "Threshold Limiting": (5, 6),
        "AADS Non-decoy": (4, 3),
        "MPC Predictive": (6, -2),
    }
    for i, model in enumerate(MODEL_ORDER):
        dx, dy = offsets[model]
        ax.annotate(
            SHORT_LABELS[model],
            (x_vals[i], y_vals[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center" if model == "DecoySlice" else "left",
            va="center",
            fontsize=6,
        )
    ax.set_xlabel("App RTT p95 (ms)")
    ax.set_ylabel("Avg. infection ratio")
    ax.annotate(
        "lower-left is better",
        xy=(0.055, 0.055),
        xytext=(0.055, 0.095),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.6},
        color="#777777",
        fontsize=6,
        ha="left",
        va="center",
    )
    x_pad = max((np.nanmax(x_vals) - np.nanmin(x_vals)) * 0.30, 0.10)
    y_pad = max((np.nanmax(y_vals) - np.nanmin(y_vals)) * 0.12, 0.02)
    ax.set_xlim(np.nanmin(x_vals) - x_pad, np.nanmax(x_vals) + x_pad)
    ax.set_ylim(max(0.0, np.nanmin(y_vals) - y_pad), np.nanmax(y_vals) + y_pad)
    finish_axis(ax)
    return save_figure(fig, out_dir, "security_performance_tradeoff")


def latex_snippets(out_dir: Path) -> Path:
    snippets = r"""\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/paper_stats/security_effectiveness.pdf}
  \caption{Security effectiveness comparison in terms of average and peak infection ratios.}
  \label{fig:security_effectiveness}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/paper_stats/honeypot_capture.pdf}
  \caption{Honeypot capture capability measured by captured packets and bytes.}
  \label{fig:honeypot_capture}
\end{figure}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/paper_stats/service_performance.pdf}
  \caption{Service performance comparison in business goodput, application goodput, and tail RTT.}
  \label{fig:service_performance}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/paper_stats/resource_cost.pdf}
  \caption{Resource cost comparison in average CPU usage and CPU cost per protected byte.}
  \label{fig:resource_cost}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/paper_stats/security_performance_tradeoff.pdf}
  \caption{Security-performance trade-off between tail application latency and average infection ratio.}
  \label{fig:security_performance_tradeoff}
\end{figure}
"""
    path = out_dir / "latex_include_snippets.txt"
    path.write_text(snippets, encoding="utf-8")
    print(f"Saved: {path}")
    return path


def main() -> int:
    args = parse_args()
    wide_path = Path(args.wide)
    long_path = Path(args.long)
    out_dir = Path(args.out_dir)

    require_inputs(wide_path, long_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    rows, columns = read_wide_csv(wide_path)
    validate(rows, columns)
    rows = ordered_rows(rows)

    print(f"Wide input: {wide_path}")
    print(f"Long input: {long_path}")
    print(f"Models: {', '.join(row['model'] for row in rows)}")
    print("Field check: ok")

    plot_security_effectiveness(rows, out_dir)
    plot_honeypot_capture(rows, out_dir)
    plot_service_performance(rows, out_dir)
    plot_resource_cost(rows, out_dir)
    plot_security_performance_tradeoff(rows, out_dir)
    latex_snippets(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
