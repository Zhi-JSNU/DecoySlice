from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .dynamics import DynParams, Bounds, normalize_state
from .costs import CostSpec
from .utils import clip, append_csv_row, log


@dataclass
class GameSolution:
    t: np.ndarray
    traj: np.ndarray  # (T+1, 5)
    delta: np.ndarray
    alpha: np.ndarray
    J_att: float
    J_def: float
    iters: int


def _fa_scalar(delta: float, spec: CostSpec) -> float:
    d = abs(delta)
    if spec.kind == "linear":
        return spec.kappa * d
    pwr = 2.0 if spec.kind in {"quadratic", "convex"} else spec.power
    return spec.kappa * (d ** pwr)


def _fh_scalar(alpha: float, spec: CostSpec) -> float:
    a = abs(alpha)
    if spec.kind == "linear":
        return spec.kappa * a
    pwr = 2.0 if spec.kind in {"quadratic", "convex"} else spec.power
    return spec.kappa * (a ** pwr)


def _rollout_and_linearization(
    init_state: np.ndarray,
    delta: np.ndarray,
    alpha: np.ndarray,
    p: DynParams,
    b: Bounds,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(delta)
    traj = np.zeros((T + 1, 5), dtype=np.float64)
    A = np.zeros((T, 5, 5), dtype=np.float64)
    Bd = np.zeros((T, 5), dtype=np.float64)
    Ba = np.zeros((T, 5), dtype=np.float64)

    x = normalize_state(init_state.astype(np.float64))
    traj[0] = x

    for k in range(T):
        S, I, U, V, R = x.tolist()
        dlt = clip(float(delta[k]), b.delta_min, b.delta_max)
        alp = clip(float(alpha[k]), b.alpha_min, b.alpha_max)

        infect = p.beta * S * I
        direct = dlt * S
        recover = p.gamma * I
        patch = p.eta * V
        leak = p.xi * V
        capture = alp * U * I
        cleanup = p.lam * V

        dS = p.mu * R - infect - direct + recover + patch - p.mu * S
        dI = infect + direct - recover - patch + leak - p.mu * I
        dU = p.phi * R - capture + cleanup - p.epsilon * U - p.mu * U
        dV = capture - cleanup - leak - p.mu * V
        dR = p.epsilon * U + p.mu * (S + I + U + V) - p.phi * R - p.mu * R

        g = x + dt * np.array([dS, dI, dU, dV, dR], dtype=np.float64)
        ssum = float(np.sum(g))
        if ssum <= 0.0:
            y = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            x = y
            traj[k + 1] = x
            continue
        y = g / ssum
        I5 = np.eye(5, dtype=np.float64)
        ones = np.ones((5, 1), dtype=np.float64)
        dy_dg = (I5 * ssum - (g.reshape(5, 1) @ ones.T)) / (ssum * ssum)

        df_dx = np.array([
            [-(p.beta * I + dlt + p.mu), -p.beta * S + p.gamma, 0.0, p.eta, p.mu],
            [p.beta * I + dlt, p.beta * S - p.gamma - p.mu, 0.0, -p.eta + p.xi, 0.0],
            [0.0, -alp * U, -(alp * I + p.epsilon + p.mu), p.lam, p.phi],
            [0.0, alp * U, alp * I, -(p.lam + p.xi + p.mu), 0.0],
            [p.mu, p.mu, p.epsilon + p.mu, p.mu, -(p.phi + p.mu)],
        ], dtype=np.float64)

        dg_dx = np.eye(5, dtype=np.float64) + dt * df_dx
        dg_ddelta = dt * np.array([-S, S, 0.0, 0.0, 0.0], dtype=np.float64)
        dg_dalpha = dt * np.array([0.0, 0.0, -U * I, U * I, 0.0], dtype=np.float64)

        A[k] = dy_dg @ dg_dx
        Bd[k] = dy_dg @ dg_ddelta
        Ba[k] = dy_dg @ dg_dalpha

        x = y
        traj[k + 1] = x

    return traj, A, Bd, Ba


def _compute_costates(
    init_state: np.ndarray,
    delta: np.ndarray,
    alpha: np.ndarray,
    p: DynParams,
    b: Bounds,
    attacker_cost: CostSpec,
    defender_cost: CostSpec,
    c1: float,
    c2: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T = len(delta)
    traj, A, _, _ = _rollout_and_linearization(init_state, delta, alpha, p, b, dt=dt)

    lam_a = np.zeros((T + 1, 5), dtype=np.float64)
    for k in range(T - 1, -1, -1):
        S, I, U, V, R = traj[k]
        dLdx = dt * np.array([-_fa_scalar(float(delta[k]), attacker_cost), c1, 0.0, 0.0, 0.0], dtype=np.float64)
        lam_a[k] = dLdx + A[k].T @ lam_a[k + 1]

    lam_h = np.zeros((T + 1, 5), dtype=np.float64)
    for k in range(T - 1, -1, -1):
        S, I, U, V, R = traj[k]
        dLdx = dt * np.array([0.0, c1, _fh_scalar(float(alpha[k]), defender_cost), -c2 * p.eta, 0.0], dtype=np.float64)
        lam_h[k] = dLdx + A[k].T @ lam_h[k + 1]

    return traj, lam_a, lam_h


def _update_controls_switching(
    traj: np.ndarray,
    lam_a: np.ndarray,
    lam_h: np.ndarray,
    delta: np.ndarray,
    alpha: np.ndarray,
    b: Bounds,
    attacker_cost: CostSpec,
    defender_cost: CostSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(delta)
    new_delta = delta.copy()
    new_alpha = alpha.copy()

    for k in range(T):
        S, I, U, V, R = traj[k]
        sw_d = float(lam_a[k + 1, 1] - lam_a[k + 1, 0])
        if attacker_cost.kind == "linear":
            d_star = b.delta_max if sw_d > attacker_cost.kappa else b.delta_min
        else:
            if sw_d <= 0.0:
                d_star = b.delta_min
            else:
                pwr = 2.0 if attacker_cost.kind in {"quadratic", "convex"} else float(attacker_cost.power)
                denom = float(attacker_cost.kappa) * pwr + 1e-12
                d_star = (sw_d / denom) ** (1.0 / max(1e-6, (pwr - 1.0)))
                d_star = float(np.clip(d_star, b.delta_min, b.delta_max))
        new_delta[k] = d_star

        sw_a = float((lam_h[k + 1, 3] - lam_h[k + 1, 2]) * I)
        if defender_cost.kind == "linear":
            a_star = b.alpha_min if (defender_cost.kappa + sw_a) > 0.0 else b.alpha_max
        else:
            z = -sw_a
            if z <= 0.0:
                a_star = b.alpha_min
            else:
                pwr = 2.0 if defender_cost.kind in {"quadratic", "convex"} else float(defender_cost.power)
                denom = float(defender_cost.kappa) * pwr + 1e-12
                a_star = (z / denom) ** (1.0 / max(1e-6, (pwr - 1.0)))
                a_star = float(np.clip(a_star, b.alpha_min, b.alpha_max))
        new_alpha[k] = a_star

    return new_delta, new_alpha


def solve_game_fbe(
    horizon_steps: int,
    init_state: np.ndarray,
    p: DynParams,
    b: Bounds,
    attacker_cost: CostSpec,
    defender_cost: CostSpec,
    cfg: Dict[str, float],
    trace_csv_path: str,
    dt: float = 1.0,
    verbose: bool = True,
) -> GameSolution:
    max_iter = int(cfg["max_iter"])
    tol = float(cfg["tol"])
    relax = float(cfg.get("relax", 0.25))
    c1 = float(cfg.get("c1", 1.0))
    c2 = float(cfg.get("c2", 1.0))

    T = horizon_steps
    t = np.arange(T + 1, dtype=np.float64) * dt
    delta = np.full((T,), 0.2, dtype=np.float64)
    alpha = np.full((T,), 0.2, dtype=np.float64)

    header = ["iter", "diff", "J_att", "J_def", "delta_mean", "delta_max", "alpha_mean", "alpha_max", "I_peak", "V_peak", "R_final", "relax", "dt"]

    it_used = 0
    for it in range(max_iter):
        it_used = it + 1
        traj, lam_a, lam_h = _compute_costates(init_state, delta, alpha, p, b, attacker_cost, defender_cost, c1, c2, dt)
        delta_star, alpha_star = _update_controls_switching(traj, lam_a, lam_h, delta, alpha, b, attacker_cost, defender_cost)
        new_delta = np.clip((1.0 - relax) * delta + relax * delta_star, b.delta_min, b.delta_max)
        new_alpha = np.clip((1.0 - relax) * alpha + relax * alpha_star, b.alpha_min, b.alpha_max)
        diff = float(np.max(np.abs(new_delta - delta)) + np.max(np.abs(new_alpha - alpha)))
        delta, alpha = new_delta, new_alpha

        traj2, _, _, _ = _rollout_and_linearization(init_state, delta, alpha, p, b, dt=dt)
        Ja = 0.0
        Jh = 0.0
        for k in range(T):
            S, I, U, V, R = traj2[k]
            Ja += dt * (c1 * I - _fa_scalar(float(delta[k]), attacker_cost) * S)
            Jh += dt * (c1 * I + _fh_scalar(float(alpha[k]), defender_cost) * U - c2 * p.eta * V)

        append_csv_row(trace_csv_path, header, [it, diff, Ja, Jh, float(delta.mean()), float(delta.max()), float(alpha.mean()), float(alpha.max()), float(traj2[:,1].max()), float(traj2[:,3].max()), float(traj2[-1,4]), float(relax), float(dt)])
        if verbose:
            log(f"[GAME-PMP] iter={it:03d} diff={diff:.6e} Ja={Ja:.6f} Jh={Jh:.6f} delta(mean,max)=({delta.mean():.3f},{delta.max():.3f}) alpha(mean,max)=({alpha.mean():.3f},{alpha.max():.3f}) I_peak={traj2[:,1].max():.3f} V_peak={traj2[:,3].max():.3f}")
        if diff < tol:
            break

    traj_final, _, _, _ = _rollout_and_linearization(init_state, delta, alpha, p, b, dt=dt)
    Ja_f = 0.0
    Jh_f = 0.0
    for k in range(T):
        S, I, U, V, R = traj_final[k]
        Ja_f += dt * (c1 * I - _fa_scalar(float(delta[k]), attacker_cost) * S)
        Jh_f += dt * (c1 * I + _fh_scalar(float(alpha[k]), defender_cost) * U - c2 * p.eta * V)

    return GameSolution(t=t, traj=traj_final, delta=delta, alpha=alpha, J_att=float(Ja_f), J_def=float(Jh_f), iters=it_used)


def solve_defender_br_fixed_delta(
    horizon_steps: int,
    init_state: np.ndarray,
    delta_fixed: np.ndarray,
    p: DynParams,
    b: Bounds,
    defender_cost: CostSpec,
    cfg: Dict[str, float],
    trace_csv_path: str,
    dt: float = 1.0,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    max_iter = int(cfg["max_iter"])
    tol = float(cfg["tol"])
    relax = float(cfg.get("relax", 0.25))
    c1 = float(cfg.get("c1", 1.0))
    c2 = float(cfg.get("c2", 1.0))

    T = int(horizon_steps)
    delta_fixed = np.asarray(delta_fixed, dtype=np.float64).reshape(-1)
    if len(delta_fixed) != T:
        if len(delta_fixed) <= 0:
            raise ValueError("delta_fixed must be non-empty")
        reps = int(np.ceil(T / len(delta_fixed)))
        delta_fixed = np.tile(delta_fixed, reps)[:T]

    alpha = np.full((T,), 0.2, dtype=np.float64)
    header = ["iter", "diff", "J_def", "alpha_mean", "alpha_max", "I_peak", "V_peak", "R_final", "relax", "dt"]

    it_used = 0
    for it in range(max_iter):
        it_used = it + 1
        traj, _, lam_h = _compute_costates(
            init_state=init_state,
            delta=delta_fixed,
            alpha=alpha,
            p=p,
            b=b,
            attacker_cost=CostSpec(kind="linear", kappa=0.0, power=1.0),
            defender_cost=defender_cost,
            c1=c1,
            c2=c2,
            dt=dt,
        )
        _, alpha_star = _update_controls_switching(traj, np.zeros_like(lam_h), lam_h, delta_fixed, alpha, b, CostSpec(kind="linear", kappa=0.0, power=1.0), defender_cost)
        new_alpha = np.clip((1.0 - relax) * alpha + relax * alpha_star, b.alpha_min, b.alpha_max)
        diff = float(np.max(np.abs(new_alpha - alpha)))
        alpha = new_alpha

        traj2, _, _, _ = _rollout_and_linearization(init_state, delta_fixed, alpha, p, b, dt=dt)
        Jh = 0.0
        for k in range(T):
            _, I, U, V, _ = traj2[k]
            Jh += dt * (c1 * I + _fh_scalar(float(alpha[k]), defender_cost) * U - c2 * p.eta * V)
        append_csv_row(trace_csv_path, header, [it, diff, Jh, float(alpha.mean()), float(alpha.max()), float(traj2[:,1].max()), float(traj2[:,3].max()), float(traj2[-1,4]), float(relax), float(dt)])
        if verbose:
            log(f"[DEF-BR] iter={it:03d} diff={diff:.6e} J_def={Jh:.6f} alpha(mean,max)=({alpha.mean():.3f},{alpha.max():.3f})")
        if diff < tol:
            break

    traj_final, _, _, _ = _rollout_and_linearization(init_state, delta_fixed, alpha, p, b, dt=dt)
    Jh_f = 0.0
    for k in range(T):
        _, I, U, V, _ = traj_final[k]
        Jh_f += dt * (c1 * I + _fh_scalar(float(alpha[k]), defender_cost) * U - c2 * p.eta * V)
    return traj_final, alpha, float(Jh_f), it_used

