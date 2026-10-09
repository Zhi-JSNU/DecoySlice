from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal


@dataclass
class CostSpec:
    kind: Literal["quadratic", "power", "linear", "convex"] = "quadratic"
    kappa: float = 1.0
    power: float = 2.0


def attack_cost(delta: float, s: float, spec: CostSpec) -> float:
    if spec.kind in {"quadratic", "convex"}:
        return spec.kappa * (delta ** 2) * max(0.0, s)
    if spec.kind == "linear":
        return spec.kappa * abs(delta) * max(0.0, s)
    return spec.kappa * (abs(delta) ** spec.power) * max(0.0, s)


def defender_cost(alpha: float, u: float, spec: CostSpec) -> float:
    if spec.kind in {"quadratic", "convex"}:
        return spec.kappa * (alpha ** 2) * max(0.0, u)
    if spec.kind == "linear":
        return spec.kappa * abs(alpha) * max(0.0, u)
    return spec.kappa * (abs(alpha) ** spec.power) * max(0.0, u)


def reward_cmdp(
    I: float,
    U: float,
    V: float,
    V_prev: float,
    patch_flow: float,
    capture_flow: float,
    Cmec: float,
    Cmax: float,
    qlat: float,
    qlat_max: float,
    alpha: float,
    alpha_prev: float,
    w: Dict[str, float],
    theta: float = 0.0,
    theta_prev: float = 0.0,
    eta: float = 0.0,
    eta_prev: float = 0.0,
    Lbw: float = 0.0,
    Bslice: float = 0.0,
) -> float:
    """
    Reward shaped toward the paper's intended qualitative behavior:
    - keep I low, especially around/after flood onset
    - encourage actual capture and patch recovery (not only stockpiling U)
    - mildly penalize resource overuse and control chattering
    """
    infect_loss = float(w.get("w_infect", 3.5)) * float(I)
    trap_cost = float(w.get("w_trap_cost", 0.25)) * (float(alpha) ** 2) * float(U)
    recover_gain = float(w.get("w_recover", 1.8)) * float(max(0.0, patch_flow))
    capture_gain = float(w.get("w_capture", 1.0)) * float(max(0.0, capture_flow))
    v_gain = float(w.get("w_v", 0.10)) * float(max(0.0, float(V) - float(V_prev)))

    mec_pen = float(w.get("w_mec", 0.35)) * max(0.0, float(Cmec) - float(Cmax))
    smooth_pen = float(w.get("w_smooth", 0.03)) * (
        abs(float(alpha) - float(alpha_prev))
        + abs(float(theta) - float(theta_prev))
        + abs(float(eta) - float(eta_prev))
    )

    patch_pen = float(w.get("w_patch", 0.10)) * (float(eta) ** 2) * max(1e-8, float(V))
    qos_violate = max(0.0, float(qlat) - float(qlat_max))
    qos_pen = float(w.get("w_qos_violate", 2.0)) * qos_violate

    bw_gain = float(w.get("w_bw", 0.10)) * float(Lbw)
    slice_gain = float(w.get("w_slice", 0.08)) * float(Bslice)
    util_gain = float(w.get("w_util", 0.03)) * min(float(Cmec), float(Cmax))

    return (
        -(infect_loss + trap_cost + mec_pen + smooth_pen + patch_pen + qos_pen)
        + recover_gain + capture_gain + v_gain + bw_gain + slice_gain + util_gain
    )

