from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass

class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros((size, 1), dtype=np.float32)
        self.cost = np.zeros((size, 1), dtype=np.float32)
        self.nxt = np.zeros((size, obs_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)
        self.size = size
        self.ptr = 0
        self.len = 0

    def add(self, o, a, r, c, n, d):
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.cost[self.ptr] = c
        self.nxt[self.ptr] = n
        self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.size
        self.len = min(self.len + 1, self.size)

    def sample(self, batch: int):
        idx = np.random.randint(0, self.len, size=batch)
        return (
            torch.tensor(self.obs[idx]),
            torch.tensor(self.act[idx]),
            torch.tensor(self.rew[idx]),
            torch.tensor(self.cost[idx]),
            torch.tensor(self.nxt[idx]),
            torch.tensor(self.done[idx]),
        )


class Mlp(nn.Module):
    def __init__(self, inp: int, out: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inp, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x):
        return self.net(x)


class GaussianPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        log_std_min: float = -20,
        log_std_max: float = 2,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.backbone = Mlp(obs_dim, hidden, hidden=hidden)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, obs):
        h = self.backbone(obs)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        pre_tanh = mu + std * eps

        a_raw = torch.tanh(pre_tanh)  # [-1,1]
        a = 0.5 * (a_raw + 1.0)       # [0,1]

        log_prob = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2 * log_std + np.log(2 * np.pi))
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        log_prob -= torch.log(1 - a_raw.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        log_prob -= float(self.act_dim) * np.log(2.0)
        return a, log_prob


@dataclass
class SacCfg:
    gamma: float
    tau: float
    lr_actor: float
    lr_critic: float
    lr_alpha: float
    lr_lambda: float
    target_entropy: float
    grad_clip: float
    # ✅ 新增：是否启用拉格朗日约束乘子
    use_lagrangian: bool = True
    # 在线阶段：为 True 时跳过 opt_actor（critic / 熵 / lambda 仍可更新）
    freeze_actor: bool = False


def _softplus_inverse(y: float) -> float:
    y = float(max(1e-8, y))
    return float(np.log(np.expm1(y)))


class SacLagrangian:
    """
    SAC-Lagrangian：max E[r - lambda * cost]
    若 cfg.use_lagrangian=False，则退化为 vanilla SAC：max E[r]
    """

    def __init__(self, obs_dim: int, act_dim: int, cfg: SacCfg, device: str = "cpu"):
        self.device = device
        self.cfg = cfg
        self.act_dim = act_dim

        self.actor = GaussianPolicy(obs_dim, act_dim).to(device)
        self.q1 = Mlp(obs_dim + act_dim, 1).to(device)
        self.q2 = Mlp(obs_dim + act_dim, 1).to(device)
        self.q1_t = Mlp(obs_dim + act_dim, 1).to(device)
        self.q2_t = Mlp(obs_dim + act_dim, 1).to(device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())

        self.log_alpha = torch.tensor(0.0, requires_grad=True, device=device)

        # dual variable parameter (unconstrained), mapped to lambda via softplus
        self.lambda_c = torch.tensor(0.0, requires_grad=False, device=device)

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.lr_critic)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @property
    def lagrange(self):
        if not bool(self.cfg.use_lagrangian):
            return torch.tensor(0.0, device=self.device)
        return F.softplus(self.lambda_c)

    def update_lambda_on_policy(self, mean_cost: float, cost_limit: float = 0.0) -> float:
        """
        Dual ascent (projected):
          lambda <- max(0, lambda + lr_lambda * (mean_cost - cost_limit))
        若 use_lagrangian=False：保持 lambda=0
        """
        if not bool(self.cfg.use_lagrangian):
            self.lambda_c.data.copy_(torch.tensor(-20.0, device=self.device))
            return 0.0

        lam = float(self.lagrange.detach().cpu().item())
        lam = max(0.0, lam + float(self.cfg.lr_lambda) * (float(mean_cost) - float(cost_limit)))
        inv = _softplus_inverse(lam) if lam > 1e-8 else -20.0
        self.lambda_c.data.copy_(torch.tensor(inv, device=self.device))
        return lam

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if deterministic:
            mu, _ = self.actor.forward(o)
            a_raw = torch.tanh(mu)
            a = 0.5 * (a_raw + 1.0)
        else:
            a, _ = self.actor.sample(o)
        return a.squeeze(0).detach().cpu().numpy()

    def update(self, batch, cost_limit: float):
        o, a, r, c, n, d = [x.to(self.device) for x in batch]

        with torch.no_grad():
            a2, logp2 = self.actor.sample(n)
            q1n = self.q1_t(torch.cat([n, a2], dim=-1))
            q2n = self.q2_t(torch.cat([n, a2], dim=-1))
            qn = torch.min(q1n, q2n) - self.alpha * logp2

            if bool(self.cfg.use_lagrangian):
                target = r - self.lagrange * c + self.cfg.gamma * (1 - d) * qn
            else:
                target = r + self.cfg.gamma * (1 - d) * qn

        q1v = self.q1(torch.cat([o, a], dim=-1))
        q2v = self.q2(torch.cat([o, a], dim=-1))
        loss_q = F.mse_loss(q1v, target) + F.mse_loss(q2v, target)

        self.opt_q.zero_grad()
        loss_q.backward()
        nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), self.cfg.grad_clip)
        self.opt_q.step()

        a_pi, logp = self.actor.sample(o)
        q1p = self.q1(torch.cat([o, a_pi], dim=-1))
        q2p = self.q2(torch.cat([o, a_pi], dim=-1))
        qp = torch.min(q1p, q2p)
        loss_actor = (self.alpha * logp - qp).mean()

        fa = bool(getattr(self.cfg, "freeze_actor", False))
        if not fa:
            self.opt_actor.zero_grad()
            loss_actor.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
            self.opt_actor.step()

        loss_alpha = -(self.log_alpha * (logp + self.cfg.target_entropy).detach()).mean()
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_t.parameters()):
                pt.data.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p.data)
            for p, pt in zip(self.q2.parameters(), self.q2_t.parameters()):
                pt.data.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p.data)

        mean_cost = float(c.mean().detach().cpu().item())
        return {
            "loss_q": float(loss_q.detach().cpu().item()),
            "loss_actor": float(loss_actor.detach().cpu().item()),
            "alpha": float(self.alpha.detach().cpu().item()),
            "lambda": float(self.lagrange.detach().cpu().item()),
            "mean_cost": mean_cost,
            "actor_frozen": bool(getattr(self.cfg, "freeze_actor", False)),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "q1_t": self.q1_t.state_dict(),
                "q2_t": self.q2_t.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "lambda_c": self.lambda_c.detach().cpu(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ck["actor"])
        self.q1.load_state_dict(ck["q1"])
        self.q2.load_state_dict(ck["q2"])
        self.q1_t.load_state_dict(ck["q1_t"])
        self.q2_t.load_state_dict(ck["q2_t"])
        self.log_alpha.data.copy_(ck["log_alpha"].to(self.device))
        self.lambda_c.data.copy_(ck["lambda_c"].to(self.device))


