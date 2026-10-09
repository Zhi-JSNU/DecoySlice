from __future__ import annotations

import os
from typing import Dict, List, Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _savefig(path: str) -> str:
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_game_solution(out_dir: str, t: np.ndarray, traj: np.ndarray, delta: np.ndarray, alpha: np.ndarray) -> List[str]:
    out_dir = _ensure_dir(out_dir)
    paths: List[str] = []
    labels = ["S(t)", "I(t)", "U(t)", "V(t)", "R(t)"]

    plt.figure()
    for i in range(min(traj.shape[1], 5)):
        plt.plot(t, traj[:, i], label=labels[i])
    plt.xlabel("t")
    plt.ylabel("ratio")
    plt.title("Game/BR: SIUVR trajectory")
    plt.legend()
    paths.append(_savefig(os.path.join(out_dir, "game_SIUVR.png")))

    t_ctrl = t[:-1] if len(t) == len(delta) + 1 else t[: len(delta)]
    plt.figure()
    plt.plot(t_ctrl, delta, label="delta(t) (attacker)")
    plt.plot(t_ctrl, alpha, label="alpha(t) (defender)")
    plt.xlabel("t")
    plt.ylabel("control")
    plt.title("Game/BR controls")
    plt.legend()
    paths.append(_savefig(os.path.join(out_dir, "game_controls.png")))
    return paths


def plot_rl_curves(out_dir: str, logs: Dict[str, Sequence[float]]) -> List[str]:
    out_dir = _ensure_dir(out_dir)
    paths: List[str] = []
    for key, title, fname in [
        ("episode_return", "RL: episode return", "rl_episode_return.png"),
        ("episode_cost", "RL: mean constraint cost", "rl_mean_cost.png"),
        ("lambda", "RL: Lagrange multiplier", "rl_lambda.png"),
    ]:
        arr = np.asarray(logs.get(key, []), dtype=np.float64)
        if len(arr) > 0:
            plt.figure()
            plt.plot(np.arange(len(arr)), arr, label=key)
            plt.xlabel("episode")
            plt.title(title)
            plt.legend()
            paths.append(_savefig(os.path.join(out_dir, fname)))
    return paths


def plot_eval_trajectory(out_dir: str, traj: np.ndarray, actions: np.ndarray, deltas: np.ndarray, info_series: Dict[str, np.ndarray]) -> List[str]:
    out_dir = _ensure_dir(out_dir)
    paths: List[str] = []
    t_state = np.arange(traj.shape[0])
    t_ctrl = np.arange(actions.shape[0])
    labels = ["S(t)", "I(t)", "U(t)", "V(t)", "R(t)"]

    plt.figure()
    for i in range(min(traj.shape[1], 5)):
        plt.plot(t_state, traj[:, i], label=labels[i])
    plt.xlabel("step")
    plt.ylabel("ratio")
    plt.title("Eval: SIUVR")
    plt.legend()
    paths.append(_savefig(os.path.join(out_dir, "eval_SIUVR.png")))

    plt.figure()
    plt.plot(t_ctrl, actions[:, 0], label="alpha")
    plt.plot(t_ctrl, actions[:, 1], label="theta")
    plt.plot(t_ctrl, actions[:, 2], label="eta")
    plt.xlabel("step")
    plt.ylabel("action")
    plt.title("Eval: actions")
    plt.legend()
    paths.append(_savefig(os.path.join(out_dir, "eval_actions.png")))

    plt.figure()
    plt.plot(t_ctrl, deltas, label="delta")
    plt.xlabel("step")
    plt.ylabel("delta")
    plt.title("Eval: attacker intensity")
    plt.legend()
    paths.append(_savefig(os.path.join(out_dir, "eval_delta.png")))

    for k in ["Bslice", "Cmec", "Lbw", "Qlat", "constraint", "reward"]:
        arr = np.asarray(info_series.get(k, []), dtype=np.float64)
        if len(arr) > 0:
            plt.figure()
            plt.plot(np.arange(len(arr)), arr, label=k)
            plt.xlabel("step")
            plt.title(f"Eval: {k}")
            plt.legend()
            paths.append(_savefig(os.path.join(out_dir, f"eval_{k}.png")))
    return paths

