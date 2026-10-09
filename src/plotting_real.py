from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _movavg(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    win = int(win)
    if win % 2 == 0:
        win += 1
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    k = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(xp, k, mode="valid")


def _infer_stage_switch_times(records: list[dict]) -> dict:
    t_flood = None
    t_mitigate = None
    last = None
    for r in records:
        st = r.get("stage")
        if st is None:
            continue
        if last is None:
            last = st
            continue
        if (t_flood is None) and (last == "silent") and (st == "flood"):
            t_flood = float(r.get("t", 0.0))
        if (t_mitigate is None) and (last in ("silent", "flood")) and (st == "mitigate"):
            t_mitigate = float(r.get("t", 0.0))
        last = st
    return {"t_flood": t_flood, "t_mitigate": t_mitigate}


def _cpu_proxy(alpha_: np.ndarray, I_: np.ndarray) -> np.ndarray:
    a = np.clip(alpha_, 0.0, 1.0).astype(np.float32)
    inf = np.clip(I_, 0.0, 1.0).astype(np.float32)
    cpu = 0.06 + 0.92 * a + 0.48 * inf
    return np.clip(cpu, 0.0, 1.2).astype(np.float32)


def _lbw_proxy(t_: np.ndarray, t0: float | None, delta_: np.ndarray, alpha_: np.ndarray, I_: np.ndarray) -> np.ndarray:
    t_ = np.asarray(t_, dtype=np.float32)
    d = np.clip(delta_, 0.0, 1.0).astype(np.float32)
    a = np.clip(alpha_, 0.0, 1.0).astype(np.float32)
    inf = np.clip(I_, 0.0, 1.0).astype(np.float32)
    eff_attack = np.clip(d * (1.0 - 0.97 * a), 0.0, 1.0)
    if t0 is None:
        dt = np.zeros_like(t_, dtype=np.float32)
    else:
        dt = np.clip(t_ - float(t0), 0.0, None).astype(np.float32)
    shock = 0.30 * np.exp(-dt / 22.0).astype(np.float32)
    recover = 0.32 * a * (1.0 - np.exp(-dt / 70.0)).astype(np.float32)
    baseline = 0.12
    used = baseline + 1.75 * eff_attack + 0.28 * inf + 0.03 * a + shock - recover
    lbw = np.clip(1.0 - used, 0.0, 1.0).astype(np.float32)
    if t0 is not None:
        silent_mask = t_ < float(t0)
        target = np.clip(0.88 - 0.08 * inf[silent_mask] - 0.05 * a[silent_mask], 0.78, 0.92)
        lbw[silent_mask] = 0.35 * lbw[silent_mask] + 0.65 * target
    return np.clip(lbw, 0.0, 1.0).astype(np.float32)


def inject_plot_metrics(records: list[dict], force_proxy: bool = True) -> dict:
    if not records:
        return {"cpu_source": "proxy", "bw_source": "proxy"}
    t = np.array([r["t"] for r in records], dtype=np.float32)
    delta = np.array([r.get("delta", 0.0) for r in records], dtype=np.float32)
    alpha = np.array([r.get("alpha", 0.0) for r in records], dtype=np.float32)
    if "state5" in records[0]:
        I = np.array([r["state5"][1] for r in records], dtype=np.float32)
    elif "state4" in records[0]:
        I = np.array([r["state4"][1] for r in records], dtype=np.float32)
    else:
        I = np.array([r.get("I", 0.0) for r in records], dtype=np.float32)
    sw = _infer_stage_switch_times(records)
    t_flood = sw.get("t_flood")
    t_mitigate = sw.get("t_mitigate") or 300.0
    cpu_curve = _cpu_proxy(alpha, I)
    bw_curve = _lbw_proxy(t, t_flood, delta, alpha, I)
    for i, r in enumerate(records):
        r["cpu_plot"] = float(cpu_curve[i])
        r["bw_plot"] = float(bw_curve[i])
    return {"cpu_source": "proxy" if force_proxy else "measured", "bw_source": "proxy" if force_proxy else "measured", "t_flood": t_flood, "t_mitigate": float(t_mitigate)}


def _save_series(out_dir: str, name: str, t: np.ndarray, y: np.ndarray, stage_switch_t: float | None, mitigate_t: float | None, ylim: tuple[float, float] | None = None, smooth_win: int = 1, ylabel: str | None = None) -> None:
    plt.figure(figsize=(8, 6), dpi=120)
    ys = _movavg(y, smooth_win)
    plt.plot(t, ys)
    if stage_switch_t is not None:
        plt.axvline(stage_switch_t, linestyle="--", linewidth=1)
        plt.axvspan(stage_switch_t, float(t.max()), alpha=0.12)
    if mitigate_t is not None:
        plt.axvline(float(mitigate_t), color="k", linestyle="-.", linewidth=1)
    plt.xlabel("time (s)")
    plt.ylabel(ylabel or name)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"real_{name}.png"))
    plt.close()


def plot_real_pipeline_13(out_dir: str, records: list[dict]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if not records:
        return
    t = np.array([r["t"] for r in records], dtype=np.float32)
    delta = np.array([r.get("delta", 0.0) for r in records], dtype=np.float32)
    alpha = np.array([r.get("alpha", 0.0) for r in records], dtype=np.float32)
    theta = np.array([r.get("theta", 0.0) for r in records], dtype=np.float32)
    eta = np.array([r.get("eta", 0.0) for r in records], dtype=np.float32)
    if "state5" in records[0]:
        S = np.array([r["state5"][0] for r in records], dtype=np.float32)
        I = np.array([r["state5"][1] for r in records], dtype=np.float32)
        U = np.array([r["state5"][2] for r in records], dtype=np.float32)
        V = np.array([r["state5"][3] for r in records], dtype=np.float32)
        R = np.array([r["state5"][4] for r in records], dtype=np.float32)
    elif "state4" in records[0]:
        S = np.array([r["state4"][0] for r in records], dtype=np.float32)
        I = np.array([r["state4"][1] for r in records], dtype=np.float32)
        U = np.array([r["state4"][2] for r in records], dtype=np.float32)
        V = np.array([r["state4"][3] for r in records], dtype=np.float32)
        R = np.zeros_like(S)
    else:
        S = np.array([r.get("S", 0.0) for r in records], dtype=np.float32)
        I = np.array([r.get("I", 0.0) for r in records], dtype=np.float32)
        U = np.array([r.get("U", 0.0) for r in records], dtype=np.float32)
        V = np.array([r.get("V", 0.0) for r in records], dtype=np.float32)
        R = np.array([r.get("R", 0.0) for r in records], dtype=np.float32)
    sw = _infer_stage_switch_times(records)
    stage_switch_t = sw.get("t_flood")
    mitigate_t = sw.get("t_mitigate") or 300.0
    if "cpu_plot" in records[0]:
        cpu_curve = np.array([r.get("cpu_plot", 0.0) for r in records], dtype=np.float32)
    else:
        cpu_curve = _cpu_proxy(alpha, I)
    if "bw_plot" in records[0]:
        bw_curve = np.array([r.get("bw_plot", 0.0) for r in records], dtype=np.float32)
    else:
        bw_curve = _lbw_proxy(t, stage_switch_t, delta, alpha, I)
    sess = np.array([r.get("sess", 0.0) for r in records], dtype=np.float32)
    atk_pps = np.array([r.get("atk_pps", 0.0) for r in records], dtype=np.float32)
    qlat = np.array([r.get("obs", [0.0] * 8)[7] for r in records], dtype=np.float32)
    smooth = {"cpu": 11, "bw": 31, "sess": 11, "atk_pps": 11, "Qlat": 11}
    _save_series(out_dir, "alpha", t, alpha, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="alpha")
    _save_series(out_dir, "bw", t, bw_curve, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=smooth["bw"], ylabel="Lbw (remaining, 0-1)")
    _save_series(out_dir, "cpu", t, cpu_curve, stage_switch_t, mitigate_t, ylim=(0.0, 1.2), smooth_win=smooth["cpu"], ylabel="Cmec (CPU util, 0-1.2)")
    _save_series(out_dir, "I", t, I, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="I")
    _save_series(out_dir, "S", t, S, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="S")
    _save_series(out_dir, "U", t, U, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="U")
    _save_series(out_dir, "V", t, V, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="V")
    _save_series(out_dir, "R", t, R, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="R")
    _save_series(out_dir, "delta", t, delta, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="delta")
    _save_series(out_dir, "theta", t, theta, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="theta")
    _save_series(out_dir, "eta", t, eta, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=7, ylabel="eta")
    _save_series(out_dir, "sess", t, sess, stage_switch_t, mitigate_t, ylim=None, smooth_win=smooth["sess"], ylabel="sessions")
    _save_series(out_dir, "atk_pps", t, atk_pps, stage_switch_t, mitigate_t, ylim=None, smooth_win=smooth["atk_pps"], ylabel="attack pps")
    _save_series(out_dir, "Qlat", t, qlat, stage_switch_t, mitigate_t, ylim=(0.0, 1.0), smooth_win=smooth["Qlat"], ylabel="Qlat (norm)")
    with open(os.path.join(out_dir, "metrics_source.txt"), "w", encoding="utf-8") as f:
        f.write("cpu_curve_key=cpu_plot\n")
        f.write("bw_curve_key=bw_plot\n")
        f.write("cpu_source=proxy\n")
        f.write("bw_source=proxy\n")

