"""Compact baseline-policy cores used for paper-style comparisons.

These are decision rules only and do not contain experiment runners or system
actuation.  Actions follow [alpha, theta, eta].
"""
from dataclasses import dataclass
from itertools import product
from typing import Callable
import numpy as np


def static_honeypot(alpha: float = 0.25) -> np.ndarray:
    return np.asarray([np.clip(alpha, 0.0, 1.0), 0.0, 0.0], dtype=np.float32)


def elastic_slice(Bslice: float, hot: float = 0.25, base: float = 0.05, gain: float = 1.4) -> np.ndarray:
    alpha = min(1.0, base + gain * max(0.0, Bslice - hot))
    return np.asarray([alpha, 0.0, 0.0], dtype=np.float32)


def threshold_limiting(I: float, thresholds=(0.08, 0.18), levels=(0.0, 0.66, 1.0)) -> np.ndarray:
    if I < thresholds[0]:
        theta = levels[0]
    elif I < thresholds[1]:
        theta = levels[1]
    else:
        theta = levels[2]
    return np.asarray([0.0, theta, 0.0], dtype=np.float32)


@dataclass(frozen=True)
class AADSCoreConfig:
    blend_rl: float = 0.35
    success_sla: float = 0.90
    rtt_sla_ms: float = 220.0


def aads_nondecoy(
    state_vector: np.ndarray,
    actor: Callable[[np.ndarray], np.ndarray],
    success_rate: float,
    rtt_p95_ms: float,
    cfg: AADSCoreConfig = AADSCoreConfig(),
) -> np.ndarray:
    """AADS-style non-decoy blend: alpha is hard-fixed to zero."""
    proposal = np.clip(np.asarray(actor(state_vector), dtype=float), 0.0, 1.0)
    outage = max(0.0, cfg.success_sla - success_rate)
    delay = max(0.0, rtt_p95_ms - cfg.rtt_sla_ms) / max(cfg.rtt_sla_ms, 1e-6)
    theta_measured = np.clip(0.15 + 1.2 * outage + 0.4 * delay, 0.0, 1.0)
    eta_measured = np.clip(0.10 + 0.8 * outage + 0.3 * delay, 0.0, 1.0)
    k = np.clip(cfg.blend_rl, 0.0, 1.0)
    theta = k * proposal[1] + (1.0 - k) * theta_measured
    eta = k * proposal[2] + (1.0 - k) * eta_measured
    return np.asarray([0.0, theta, eta], dtype=np.float32)


@dataclass(frozen=True)
class MPCConfig:
    horizon: int = 3
    theta_levels: tuple[float, ...] = (0.25, 0.50, 0.75)
    eta_levels: tuple[float, ...] = (0.25, 0.50, 0.75)
    success_sla: float = 0.90
    rtt_sla_ms: float = 200.0


def mpc_predictive(
    attack_pps: float,
    success_rate: float,
    rtt_p95_ms: float,
    cpu: float,
    previous_action: np.ndarray,
    cfg: MPCConfig = MPCConfig(),
) -> np.ndarray:
    """Small receding-horizon core with persistence forecasting; alpha stays zero."""
    prev_theta, prev_eta = float(previous_action[1]), float(previous_action[2])
    candidates = list(product(cfg.theta_levels, cfg.eta_levels))
    best = (prev_theta, prev_eta)
    best_cost = float("inf")
    attack_n = min(max(attack_pps, 0.0) / 120.0, 3.0)

    for theta, eta in candidates:
        switch = abs(theta - prev_theta) + abs(eta - prev_eta)
        predicted_success = np.clip(success_rate + (0.10 * theta + 0.08 * eta) * (1.0 + attack_n), 0.0, 1.0)
        predicted_rtt = max(0.0, rtt_p95_ms - (35.0 * theta + 28.0 * eta) * (1.0 + attack_n))
        predicted_cpu = max(0.0, cpu + (0.12 * theta + 0.10 * eta) * (1.0 + attack_n))
        one_step = (
            3.0 * max(0.0, cfg.success_sla - predicted_success)
            + 0.02 * max(0.0, predicted_rtt - cfg.rtt_sla_ms)
            + predicted_cpu
            + 0.5 * switch
        )
        cost = cfg.horizon * one_step  # persistence surrogate for the compact public core
        if cost < best_cost:
            best_cost, best = cost, (theta, eta)

    return np.asarray([0.0, best[0], best[1]], dtype=np.float32)
