from __future__ import annotations

"""Online SIUVR estimator for the real pipeline.

This version aligns the real-time estimator with the paper's five-state semantics:
S, I, U, V, R. The observation fed to the controller remains 8-D as in the CMDP
paper setup, but the latent state evolution now includes the residual resource
pool R(t).
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.utils import clip


@dataclass
class SamplingCfg:
    beta_choices: Tuple[float, ...] = (0.1, 0.2, 0.3)
    delta_choices: Tuple[float, ...] = (0.1, 0.2, 0.3)
    beta_hold_steps: int = 50
    delta_hold_steps: int = 10


@dataclass
class TwoStageCfg:
    stage1_steps: int = 200
    stage2_end: int = 600

    beta_scale_silent: float = 0.02
    beta_scale_flood: float = 0.08
    delta_scale_silent: float = 0.01
    delta_scale_flood: float = 0.12
    beta_scale_mitigate: float = 0.006
    delta_scale_mitigate: float = 0.006

    phi_silent: float = 0.0008
    phi_flood: float = 0.0040
    phi_mitigate: float = 0.0010
    phi_alpha_gain: float = 0.015
    phi_max: float = 0.05

    trap_gain: float = 1.0
    trap_I_ref: float = 0.15
    hit_boost_on: float = 1.0
    hit_boost_off: float = 0.5

    lambda_clear: float = 0.14
    xi_leak: float = 0.004

    epsilon_release: float = 0.012
    epsilon_eta_gain: float = 0.35
    epsilon_release_when_safe: float = 0.08
    epsilon_I_ref: float = 0.10

    natural_recover: float = 0.002
    patch_gain: float = 0.20

    mu: float = 0.001
    state_ema: float = 0.08


class OnlineSIUVEstimator:
    def __init__(self, sampling: SamplingCfg, two_stage: TwoStageCfg, seed: int = 0):
        self.sampling = sampling
        self.two_stage = two_stage
        self.rng = random.Random(seed)

        self.beta = float(self.rng.choice(self.sampling.beta_choices))
        self.delta = float(self.rng.choice(self.sampling.delta_choices))
        self._beta_hold = int(self.sampling.beta_hold_steps)
        self._delta_hold = int(self.sampling.delta_hold_steps)

        # continuous state (sum to 1)
        self.S = 1.0
        self.I = 0.0
        self.U = 0.0
        self.V = 0.0
        self.R = 0.0

        self._S_ema = self.S
        self._I_ema = self.I
        self._U_ema = self.U
        self._V_ema = self.V
        self._R_ema = self.R

        self._infected: set[str] = set()

    @property
    def infected(self) -> List[str]:
        return sorted(self._infected)

    def _resample_if_needed(self) -> None:
        if self._beta_hold <= 0:
            self.beta = float(self.rng.choice(self.sampling.beta_choices))
            self._beta_hold = int(self.sampling.beta_hold_steps)
        if self._delta_hold <= 0:
            self.delta = float(self.rng.choice(self.sampling.delta_choices))
            self._delta_hold = int(self.sampling.delta_hold_steps)
        self._beta_hold -= 1
        self._delta_hold -= 1

    def stage(self, k: int) -> str:
        k = int(k)
        if k < int(self.two_stage.stage1_steps):
            return "silent"
        if k < int(self.two_stage.stage2_end):
            return "flood"
        return "mitigate"

    def _update_infected_set(self, ue_ips: List[str], I_frac: float) -> None:
        ue_ips = list(ue_ips or [])
        N = len(ue_ips)
        if N <= 0:
            self._infected.clear()
            return

        target = int(round(clip(I_frac, 0.0, 1.0) * N))
        self._infected.intersection_update(set(ue_ips))
        cur = len(self._infected)
        if cur == target:
            return

        max_change = max(1, int(0.25 * N))
        if target > cur:
            add_n = min(max_change, target - cur)
            candidates = [ip for ip in ue_ips if ip not in self._infected]
            self.rng.shuffle(candidates)
            for ip in candidates[:add_n]:
                self._infected.add(ip)
        else:
            rm_n = min(max_change, cur - target)
            cur_list = list(self._infected)
            self.rng.shuffle(cur_list)
            for ip in cur_list[:rm_n]:
                self._infected.discard(ip)

    def step(
        self,
        k: int,
        ue_ips: List[str],
        alpha: float,
        eta: float,
        redirect_pkts_delta: int,
    ) -> Dict[str, float]:
        self._resample_if_needed()

        alpha = float(clip(alpha, 0.0, 1.0))
        eta = float(clip(eta, 0.0, 1.0))
        S = float(clip(self.S, 0.0, 1.0))
        I = float(clip(self.I, 0.0, 1.0))
        U = float(clip(self.U, 0.0, 1.0))
        V = float(clip(self.V, 0.0, 1.0))
        R = float(clip(self.R, 0.0, 1.0))

        stage = self.stage(k)
        if stage == "silent":
            beta_scale = float(self.two_stage.beta_scale_silent)
            delta_scale = float(self.two_stage.delta_scale_silent)
            phi_base = float(self.two_stage.phi_silent)
        elif stage == "flood":
            beta_scale = float(self.two_stage.beta_scale_flood)
            delta_scale = float(self.two_stage.delta_scale_flood)
            phi_base = float(self.two_stage.phi_flood)
        else:
            beta_scale = float(self.two_stage.beta_scale_mitigate)
            delta_scale = float(self.two_stage.delta_scale_mitigate)
            phi_base = float(self.two_stage.phi_mitigate)

        hit_boost = self.two_stage.hit_boost_on if redirect_pkts_delta > 0 else self.two_stage.hit_boost_off
        mu = float(self.two_stage.mu)

        infect_rate = (self.delta * delta_scale) + (self.beta * beta_scale * I)
        infect_rate = float(clip(infect_rate, 0.0, 0.9))

        phi = phi_base + self.two_stage.phi_alpha_gain * alpha * clip(I / max(1e-6, self.two_stage.trap_I_ref), 0.0, 2.0)
        phi = float(clip(phi, 0.0, self.two_stage.phi_max))

        trap = self.two_stage.trap_gain * alpha * hit_boost * clip(I / max(1e-6, self.two_stage.trap_I_ref), 0.0, 2.0)
        trap = float(clip(trap, 0.0, 1.0))

        lam = float(clip(self.two_stage.lambda_clear, 0.0, 1.0))
        xi = float(clip(self.two_stage.xi_leak * (0.9 - 0.3 * alpha), 0.0, 1.0))

        eps = self.two_stage.epsilon_release * (1.0 + self.two_stage.epsilon_eta_gain * eta)
        if I < self.two_stage.epsilon_I_ref:
            eps += self.two_stage.epsilon_release_when_safe * (self.two_stage.epsilon_I_ref - I) / max(1e-6, self.two_stage.epsilon_I_ref)
        eps = float(clip(eps, 0.0, 1.0))

        gamma = float(clip(self.two_stage.natural_recover + self.two_stage.patch_gain * eta, 0.0, 1.0))

        # Euler update for SIUVR (dt=1)
        s_to_i = infect_rate * S
        r_to_u = phi * R
        u_to_v = trap * U
        v_to_u = lam * V
        u_to_r = eps * U
        i_to_s = gamma * I
        v_leak_to_i = xi * V

        dS = mu * R - s_to_i + i_to_s - mu * S
        dI = s_to_i - i_to_s + v_leak_to_i - mu * I
        dU = r_to_u - u_to_v + v_to_u - u_to_r - mu * U
        dV = u_to_v - v_to_u - v_leak_to_i - mu * V
        dR = u_to_r + mu * (S + I + U + V) - r_to_u - mu * R

        S2 = max(0.0, S + dS)
        I2 = max(0.0, I + dI)
        U2 = max(0.0, U + dU)
        V2 = max(0.0, V + dV)
        R2 = max(0.0, R + dR)

        total = S2 + I2 + U2 + V2 + R2
        if total <= 1e-9:
            S2, I2, U2, V2, R2 = 1.0, 0.0, 0.0, 0.0, 0.0
            total = 1.0
        S2, I2, U2, V2, R2 = S2 / total, I2 / total, U2 / total, V2 / total, R2 / total

        ema = float(clip(self.two_stage.state_ema, 0.0, 1.0))
        self._S_ema = (1.0 - ema) * S2 + ema * self._S_ema
        self._I_ema = (1.0 - ema) * I2 + ema * self._I_ema
        self._U_ema = (1.0 - ema) * U2 + ema * self._U_ema
        self._V_ema = (1.0 - ema) * V2 + ema * self._V_ema
        self._R_ema = (1.0 - ema) * R2 + ema * self._R_ema

        self.S, self.I, self.U, self.V, self.R = S2, I2, U2, V2, R2
        self._update_infected_set(ue_ips, self._I_ema)

        return {
            "S": float(self._S_ema),
            "I": float(self._I_ema),
            "U": float(self._U_ema),
            "V": float(self._V_ema),
            "R": float(self._R_ema),
            "beta": float(self.beta),
            "delta": float(self.delta),
            "stage": stage,
        }

