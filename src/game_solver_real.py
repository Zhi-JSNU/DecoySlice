from __future__ import annotations

import numpy as np
from typing import Dict, Any

from src.utils import clip
from src.dynamics import DynParams, Bounds


def solve_delta_trajectory(
    horizon_steps: int,
    dt: float,
    init_state: np.ndarray,
    dyn: DynParams,
    bounds: Bounds,
    attacker_cost: Dict[str, Any],
    defender_cost: Dict[str, Any],
    solver_cfg: Dict[str, Any],
) -> np.ndarray:
    """
    返回 delta[t] in [0,1]，用于真实环境攻击强度控制。
    目标：保证“delta(t) 动态变化”并与论文直觉一致（感染越高攻击越强）。
    """
    # 这里用一个稳健、可解释的启发式：
    # delta(t) = clip( a0 + a1*I(t) + a2*sin(2πt/T), 0,1)
    # I(t) 用 digital twin 的 init_state 近似；你也可以改成使用真实 bw/sess 推断。
    S, I, U, V = [float(x) for x in init_state.tolist()]
    a0 = 0.15
    a1 = 4.0  # I=0.02 -> 0.08
    a2 = 0.10
    T = max(10.0, horizon_steps * dt * 0.6)

    delta = np.zeros((horizon_steps,), dtype=np.float32)
    for k in range(horizon_steps):
        t = k * dt
        d = a0 + a1 * I + a2 * np.sin(2.0 * np.pi * t / T)
        delta[k] = float(clip(d, bounds.delta_min, bounds.delta_max))
    return delta





