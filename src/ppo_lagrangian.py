# src/ppo_lagrangian.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PpoActorCritic(nn.Module):
    """
    Actor outputs mean action in [0,1] using tanh squashing + affine.
    We keep a learnable log_std for stochastic exploration during training.
    """
    def __init__(self, obs_dim: int = 8, act_dim: int = 3, hidden: int = 256, log_std_init: float = -0.5):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.ones(act_dim) * float(log_std_init))

    def _dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.actor(obs)
        std = self.log_std.exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    @staticmethod
    def _squash_to_01(raw: torch.Tensor) -> torch.Tensor:
        return 0.5 * (torch.tanh(raw) + 1.0)

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, -1 + 1e-6, 1 - 1e-6)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self._dist(obs)
        raw = dist.mean if deterministic else dist.rsample()
        a = self._squash_to_01(raw)
        # log prob of raw (no tanh correction used in PPO objective here; we keep a stable approximation)
        logp = dist.log_prob(raw).sum(dim=-1)
        v = self.critic(obs).squeeze(-1)
        return a, logp, v

    def logp_of_action(self, obs: torch.Tensor, a01: torch.Tensor) -> torch.Tensor:
        # approximate inverse squash: a01 -> raw via atanh(2a-1)
        x = 2.0 * torch.clamp(a01, 1e-6, 1 - 1e-6) - 1.0
        raw = self._atanh(x)
        dist = self._dist(obs)
        return dist.log_prob(raw).sum(dim=-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


@dataclass
class PpoCfg:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 5.0
    epochs: int = 10
    minibatch: int = 256


def compute_gae(rews, vals, dones, gamma, lam):
    T = len(rews)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nt = 1.0 - float(dones[t])
        nv = vals[t + 1] if (t + 1) < len(vals) else 0.0
        delta = rews[t] + gamma * nv * nt - vals[t]
        last = delta + gamma * lam * nt * last
        adv[t] = last
    ret = adv + vals[:T]
    return adv, ret


def dual_update_lambda(lam: float, lr_lambda: float, mean_cost: float, cost_limit: float) -> float:
    lam = float(max(0.0, lam + float(lr_lambda) * (float(mean_cost) - float(cost_limit))))
    return lam

