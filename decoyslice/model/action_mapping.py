"""Continuous policy action mapping from the DecoySlice formulation."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ActionMapConfig:
    alpha_max: float = 1.0
    kappa_alpha: float = 0.90
    kappa_theta: float = 1.0
    g0: float = 0.10
    kappa_eta: float = 0.20


def map_effective_controls(
    action: np.ndarray,
    delta: float,
    alpha_resource_cap: float,
    cfg: ActionMapConfig,
) -> dict[str, float]:
    """Map [alpha, theta, eta] into alpha_eff, delta_eff and g_eff.

    Resource clipping is explicit, but this function performs no system action.
    """
    alpha, theta, eta = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)
    alpha_eff = float(np.clip(cfg.alpha_max * alpha, 0.0, max(0.0, alpha_resource_cap)))
    delta_eff = float(max(0.0, delta * (1.0 - cfg.kappa_alpha * alpha_eff - cfg.kappa_theta * theta)))
    g_eff = float(cfg.g0 + cfg.kappa_eta * eta)
    return {
        "alpha": float(alpha),
        "theta": float(theta),
        "eta": float(eta),
        "alpha_eff": alpha_eff,
        "delta_eff": delta_eff,
        "g_eff": g_eff,
    }


def recovery_flow(I: float, V: float, g_eff: float, dt: float) -> float:
    """Evidence-assisted recovery benefit, bounded by the current attack pressure."""
    return float(min(max(0.0, g_eff * V), max(0.0, I)) * max(0.0, dt))
