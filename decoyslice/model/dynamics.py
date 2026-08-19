"""Core controlled infection-decoy dynamics used by DecoySlice.

This module is intentionally library-only: it contains no simulation driver,
no attack generator, and no command-line entry point.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DynamicsParams:
    beta: float = 0.05
    gamma: float = 0.10
    mu: float = 0.001
    phi: float = 0.035
    epsilon: float = 0.03
    lambda_reset: float = 0.15
    xi: float = 0.005


def normalize(states: np.ndarray) -> np.ndarray:
    """Project each [S,I,U,V,R] slice state onto the non-negative simplex."""
    x = np.maximum(np.asarray(states, dtype=np.float64), 0.0)
    denom = x.sum(axis=-1, keepdims=True)
    fallback = np.zeros_like(x)
    fallback[..., 0] = 1.0
    return np.where(denom > 1e-12, x / np.maximum(denom, 1e-12), fallback)


def coupled_infection_pressure(I: np.ndarray, W: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """J_i = sum_j pi_ij * W_ij * I_j."""
    I = np.asarray(I, dtype=np.float64)
    return np.sum(np.asarray(pi) * np.asarray(W) * I[None, :], axis=1)


def decoy_adaptation(W: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Wbar_alpha,i = sum_j rho_ij * W_ij."""
    return np.sum(np.asarray(rho) * np.asarray(W), axis=1)


def euler_step(
    states: np.ndarray,
    delta: np.ndarray,
    alpha_eff: np.ndarray,
    g_eff: np.ndarray,
    params: DynamicsParams,
    W: np.ndarray,
    pi: np.ndarray,
    rho: np.ndarray,
    dt: float = 0.5,
) -> np.ndarray:
    """One paper-aligned Euler update for multiple defended logical slices.

    Parameters are slice-wise except the shared coupling matrices.  The function
    keeps only the state-balance equations; resource telemetry and policy logic
    live in separate modules.
    """
    x = normalize(states)
    S, I, U, V, R = x.T
    delta = np.clip(np.asarray(delta, dtype=np.float64), 0.0, None)
    alpha_eff = np.clip(np.asarray(alpha_eff, dtype=np.float64), 0.0, None)
    g_eff = np.clip(np.asarray(g_eff, dtype=np.float64), 0.0, None)

    J = coupled_infection_pressure(I, W, pi)
    Wbar = decoy_adaptation(W, rho)

    infect = (params.beta * J + delta) * S
    regular_recovery = params.gamma * I
    feedback_recovery = np.minimum(g_eff * V, I)
    capture = alpha_eff * Wbar * U * I
    reset = params.lambda_reset * V
    allocate = params.phi * Wbar * R
    release = params.epsilon * U
    failure = params.xi * V

    dS = params.mu * R - infect + regular_recovery + feedback_recovery - params.mu * S
    dI = infect - regular_recovery - feedback_recovery + failure - params.mu * I
    dU = allocate - capture + reset - release - params.mu * U
    dV = capture - reset - failure - params.mu * V
    dR = release + params.mu * (S + I + U + V) - allocate - params.mu * R

    dx = np.stack([dS, dI, dU, dV, dR], axis=-1)
    return normalize(x + float(dt) * dx)
