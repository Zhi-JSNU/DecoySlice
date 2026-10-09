from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from .dynamics import DynParams, Bounds, step_ode, normalize_state
from .utils import clip


@dataclass
class ResourceModel:
    Cmax: float = 1.0
    Cmec_alpha_w: float = 0.8
    Cmec_eta_w: float = 0.8
    Bw_theta_w: float = 0.6
    Qlat_I_w: float = 0.9
    Qlat_Cmec_w: float = 0.8
    patch_rate: float = 1.0
    Cmec_patch_w: float = 0.8


class SliceCmdpEnv:
    """
    Paper-aligned 5-state dynamics internally, 8-dim observation externally.

    Internal state: [S, I, U, V, R]
    Observation:    [S, I, U, V, Bslice, Cmec, Lbw, Qlat]
    """

    def __init__(
        self,
        init_state: np.ndarray,
        dyn_params: DynParams,
        bounds: Bounds,
        resource_model: ResourceModel,
        reward_cfg: Dict,
        qlat_max: float,
        step_sec: float,
        horizon_steps: int,
    ) -> None:
        self.p = dyn_params
        self.b = bounds
        self.rm = resource_model
        self.reward_cfg = reward_cfg
        self.qlat_max = float(qlat_max)

        self.init_state5 = normalize_state(init_state.astype(np.float64))
        self.state5 = self.init_state5.copy()

        self.step_sec = float(step_sec)
        self.horizon_steps = int(horizon_steps)

        self.t = 0
        self.Bslice = 0.0
        self.Cmec = 0.0
        self.Cmec_demand = 0.0
        self.Lbw = 0.0
        self.Qlat = 0.0

        self.alpha_prev = 0.0
        self.theta_prev = 0.0
        self.eta_prev = 0.0

    def reset(self) -> np.ndarray:
        self.state5 = self.init_state5.copy()
        self.t = 0
        self.Bslice = 0.0
        self.Cmec = 0.0
        self.Cmec_demand = 0.0
        self.Lbw = 0.0
        self.Qlat = 0.0
        self.alpha_prev = 0.0
        self.theta_prev = 0.0
        self.eta_prev = 0.0
        return self._get_obs()

    def _compute_cmec_and_cap(self, alpha: float, theta: float, eta: float, delta: float) -> float:
        S, I, U, V, R = self.state5.tolist()
        demand = (
            0.15
            + 1.20 * self.rm.Cmec_alpha_w * alpha
            + 1.10 * self.rm.Cmec_eta_w * eta
            + 0.35 * (1.0 - theta)
            + 0.45 * I
            + 0.20 * delta
            + 0.12 * (U + V)
        )
        demand = float(np.clip(demand, 0.0, 2.0))
        self.Cmec_demand = demand
        Cmax = max(self.rm.Cmax, 1e-6)
        return float(min(1.0, Cmax / max(demand, 1e-6)))

    def _update_resources(self, alpha: float, theta: float, eta: float, delta: float, cap: float) -> None:
        S, I, U, V, R = self.state5.tolist()
        self.Lbw = clip(theta - 0.30 * delta - 0.15 * I - 0.05 * (U + V), 0.0, 1.0)
        self.Bslice = clip(0.20 + 0.70 * theta - 0.35 * delta - 0.20 * I, 0.0, 1.0)
        self.Cmec = clip(self.Cmec_demand, 0.0, 2.0)
        util = clip((self.Cmec / max(self.rm.Cmax, 1e-6)) * cap, 0.0, 1.0)
        self.Qlat = clip(
            0.05 + self.rm.Qlat_I_w * I + 0.60 * (1.0 - self.Lbw) + self.rm.Qlat_Cmec_w * (1.0 - util),
            0.0,
            3.0,
        )

    def _get_obs(self) -> np.ndarray:
        S, I, U, V, R = self.state5.tolist()
        return np.array([S, I, U, V, self.Bslice, self.Cmec, self.Lbw, self.Qlat], dtype=np.float32)

    def step(self, action: np.ndarray, delta: float) -> Tuple[np.ndarray, float, float, bool, Dict]:
        alpha = clip(float(action[0]), self.b.alpha_min, self.b.alpha_max)
        theta = clip(float(action[1]), 0.0, 1.0)
        eta_a = clip(float(action[2]), 0.0, 1.0)
        delta = clip(float(delta), self.b.delta_min, self.b.delta_max)

        cap = self._compute_cmec_and_cap(alpha=alpha, theta=theta, eta=eta_a, delta=delta)

        # Stronger flood-stage engagement while staying stable.
        flood_boost = 0.85 + 0.45 * float(delta)
        alpha_eff = float(np.clip(alpha * cap * flood_boost, self.b.alpha_min, self.b.alpha_max))
        eta_eff = float(self.p.eta * eta_a * (0.55 + 0.45 * cap) * (0.90 + 0.25 * float(delta)))

        redirect_k = float(self.reward_cfg.get("redirect_k", 0.90))
        delta_eff = float(delta * max(0.0, 1.0 - redirect_k * alpha_eff))

        S0, I0, U0, V0, R0 = self.state5.tolist()
        decoy_stock = U0 + V0
        decoy_target = float(self.reward_cfg.get("decoy_target", 0.10))

        # Pull more from R during stronger attacks, release back to R when decoy stock is ample
        # and infection pressure begins easing. This sharpens the drop-then-recover behavior of R.
        phi_eff = float(self.p.phi * (0.15 + 0.85 * alpha_eff + 0.55 * delta_eff))
        release_pressure = max(0.0, decoy_stock - decoy_target)
        recovery_relief = max(0.0, 0.18 - I0)
        eps_eff = float(self.p.epsilon * (0.20 + 1.40 * release_pressure + 1.20 * recovery_relief))
        lam_eff = float(max(0.05, self.p.lam * (0.95 - 0.45 * delta_eff)))
        xi_eff = float(max(0.0, self.p.xi * (0.85 - 0.35 * alpha_eff)))

        capture_flow = float(alpha_eff * U0 * I0 * self.step_sec)
        patch_flow = float(eta_eff * V0 * self.step_sec)

        self.state5 = step_ode(
            self.state5,
            delta=delta_eff,
            alpha=alpha_eff,
            p=self.p,
            b=self.b,
            dt=self.step_sec,
            phi_override=phi_eff,
            epsilon_override=eps_eff,
            eta_override=eta_eff,
            xi_override=xi_eff,
            lam_override=lam_eff,
        )

        self._update_resources(alpha=alpha, theta=theta, eta=eta_a, delta=delta_eff, cap=cap)

        from .costs import reward_cmdp
        reward = reward_cmdp(
            I=float(self.state5[1]),
            U=float(self.state5[2]),
            V=float(self.state5[3]),
            V_prev=float(V0),
            patch_flow=float(patch_flow),
            capture_flow=float(capture_flow),
            Cmec=float(self.Cmec),
            Cmax=float(self.rm.Cmax),
            qlat=float(self.Qlat),
            qlat_max=float(self.qlat_max),
            alpha=float(alpha),
            alpha_prev=float(self.alpha_prev),
            theta=float(theta),
            theta_prev=float(self.theta_prev),
            eta=float(eta_a),
            eta_prev=float(self.eta_prev),
            Lbw=float(self.Lbw),
            Bslice=float(self.Bslice),
            w=self.reward_cfg,
        )

        self.alpha_prev = alpha
        self.theta_prev = theta
        self.eta_prev = eta_a

        constraint = float(max(0.0, self.Cmec_demand - self.rm.Cmax))
        self.t += 1
        done = self.t >= self.horizon_steps

        info = {
            "delta": float(delta),
            "delta_eff": float(delta_eff),
            "alpha": float(alpha),
            "theta": float(theta),
            "eta": float(eta_a),
            "alpha_eff": float(alpha_eff),
            "eta_eff": float(eta_eff),
            "cap": float(cap),
            "capture_flow": float(capture_flow),
            "patch_flow": float(patch_flow),
            "phi_eff": float(phi_eff),
            "eps_eff": float(eps_eff),
            "lam_eff": float(lam_eff),
            "xi_eff": float(xi_eff),
            "Bslice": float(self.Bslice),
            "Cmec": float(self.Cmec),
            "Cmec_demand": float(self.Cmec_demand),
            "Lbw": float(self.Lbw),
            "Qlat": float(self.Qlat),
        }
        return self._get_obs(), float(reward), float(constraint), bool(done), info

