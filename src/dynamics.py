from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from .utils import clip


@dataclass
class DynParams:
    beta: float
    mu: float
    gamma: float
    eta: float
    phi: float
    epsilon: float
    lam: float  # lambda
    xi: float


@dataclass
class Bounds:
    delta_min: float
    delta_max: float
    alpha_min: float
    alpha_max: float


def normalize_state(x: np.ndarray) -> np.ndarray:
    """Project a 5D state to the simplex (non-negative, sum=1)."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    s = float(np.sum(x))
    if s <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return (x / s).astype(np.float64)


def step_ode(
    state: np.ndarray,
    delta: float,
    alpha: float,
    p: DynParams,
    b: Bounds,
    dt: float = 1.0,
    phi_override: Optional[float] = None,
    epsilon_override: Optional[float] = None,
    eta_override: Optional[float] = None,
    xi_override: Optional[float] = None,
    lam_override: Optional[float] = None,
) -> np.ndarray:
    """
    5D compartment: [S, I, U, V, R]

    Paper-aligned dynamics:
      dS/dt =  mu*R - (beta*I + delta)*S + gamma*I + eta*V - mu*S
      dI/dt =  (beta*I + delta)*S - gamma*I - eta*V + xi*V - mu*I
      dU/dt =  phi*R - alpha*U*I + lam*V - epsilon*U - mu*U
      dV/dt =  alpha*U*I - lam*V - xi*V - mu*V
      dR/dt =  epsilon*U + mu*(S+I+U+V) - phi*R - mu*R
    """
    S, I, U, V, R = np.asarray(state, dtype=np.float64).tolist()
    delta = clip(float(delta), b.delta_min, b.delta_max)
    alpha = clip(float(alpha), b.alpha_min, b.alpha_max)
    dt = float(max(0.0, dt))

    phi = float(p.phi if phi_override is None else phi_override)
    eps = float(p.epsilon if epsilon_override is None else epsilon_override)
    eta = float(p.eta if eta_override is None else eta_override)
    xi = float(p.xi if xi_override is None else xi_override)
    lam = float(p.lam if lam_override is None else lam_override)

    infect = p.beta * S * I
    direct = delta * S
    recover = p.gamma * I
    patch = eta * V
    leak = xi * V
    capture = alpha * U * I
    cleanup = lam * V

    dS = p.mu * R - infect - direct + recover + patch - p.mu * S
    dI = infect + direct - recover - patch + leak - p.mu * I
    dU = phi * R - capture + cleanup - eps * U - p.mu * U
    dV = capture - cleanup - leak - p.mu * V
    dR = eps * U + p.mu * (S + I + U + V) - phi * R - p.mu * R

    dx = np.array([dS, dI, dU, dV, dR], dtype=np.float64)
    nxt = np.asarray(state, dtype=np.float64) + dt * dx
    return normalize_state(nxt)


def rollout(
    init_state: np.ndarray,
    delta_seq: np.ndarray,
    alpha_seq: np.ndarray,
    p: DynParams,
    b: Bounds,
    dt: float = 1.0,
) -> np.ndarray:
    T = len(delta_seq)
    traj = np.zeros((T + 1, 5), dtype=np.float64)
    traj[0] = normalize_state(init_state.astype(np.float64))
    for t in range(T):
        traj[t + 1] = step_ode(
            traj[t],
            delta=float(delta_seq[t]),
            alpha=float(alpha_seq[t]),
            p=p,
            b=b,
            dt=dt,
        )
    return traj

