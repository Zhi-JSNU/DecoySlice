# src/dqn_lagrangian.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


def build_action_table(alpha_levels, theta_levels, eta_levels) -> np.ndarray:
    table = []
    for a in alpha_levels:
        for th in theta_levels:
            for e in eta_levels:
                table.append([float(a), float(th), float(e)])
    return np.asarray(table, dtype=np.float32)


class DqnQNet(nn.Module):
    def __init__(self, obs_dim: int = 8, n_actions: int = 64, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Replay:
    def __init__(self, cap: int, obs_dim: int):
        self.cap = int(cap)
        self.obs = np.zeros((cap, obs_dim), dtype=np.float32)
        self.nxt = np.zeros((cap, obs_dim), dtype=np.float32)
        self.act = np.zeros((cap,), dtype=np.int64)
        self.rew = np.zeros((cap,), dtype=np.float32)
        self.done = np.zeros((cap,), dtype=np.float32)
        self.i = 0
        self.n = 0

    def add(self, o, a, r, n, d):
        self.obs[self.i] = o
        self.act[self.i] = a
        self.rew[self.i] = r
        self.nxt[self.i] = n
        self.done[self.i] = 1.0 if d else 0.0
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs: int):
        idx = np.random.randint(0, self.n, size=bs)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt[idx], self.done[idx]


@dataclass
class DqnCfg:
    gamma: float = 0.99
    lr: float = 3e-4
    batch: int = 256
    replay_size: int = 500000
    warmup_steps: int = 5000
    target_every: int = 1000
    grad_clip: float = 5.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 24000  # decay across whole training


def epsilon(cfg: DqnCfg, t: int) -> float:
    x = min(max(t, 0), int(cfg.eps_decay_steps))
    frac = x / max(1, int(cfg.eps_decay_steps))
    return float(cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start))


def dual_update_lambda(lam: float, lr_lambda: float, mean_cost: float, cost_limit: float) -> float:
    lam = float(max(0.0, lam + float(lr_lambda) * (float(mean_cost) - float(cost_limit))))
    return lam

