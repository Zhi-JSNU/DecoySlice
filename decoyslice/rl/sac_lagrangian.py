"""Core SAC-Lagrangian equations for DecoySlice.

No replay rollout, training loop, checkpoint I/O, CLI, or executable entry point
is included in this public-core version.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 3, hidden: int = 256):
        super().__init__()
        self.act_dim = act_dim
        self.backbone = MLP(obs_dim, hidden, hidden)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def distribution(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        return self.mu(h), self.log_std(h).clamp(-20.0, 2.0)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.distribution(obs)
        std = log_std.exp()
        pre_tanh = mu + std * torch.randn_like(mu)
        raw = torch.tanh(pre_tanh)
        action = 0.5 * (raw + 1.0)  # [0,1]^3

        logp = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2 * log_std + math.log(2 * math.pi))
        logp = logp.sum(dim=-1, keepdim=True)
        logp -= torch.log(1.0 - raw.square() + 1e-6).sum(dim=-1, keepdim=True)
        logp -= self.act_dim * math.log(2.0)
        return action, logp


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    target_entropy: float = -3.0
    lagrange_step_size: float = 1e-2


class SACLagrangianCore(nn.Module):
    def __init__(self, obs_dim: int = 11, act_dim: int = 3, cfg: SACConfig = SACConfig()):
        super().__init__()
        self.cfg = cfg
        self.actor = GaussianActor(obs_dim, act_dim)
        self.q1 = MLP(obs_dim + act_dim, 1)
        self.q2 = MLP(obs_dim + act_dim, 1)
        self.q1_target = MLP(obs_dim + act_dim, 1)
        self.q2_target = MLP(obs_dim + act_dim, 1)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.log_temperature = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("lagrange", torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        mu, _ = self.actor.distribution(obs)
        return 0.5 * (torch.tanh(mu) + 1.0)

    def critic_target(
        self,
        reward: torch.Tensor,
        cost: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            next_action, next_logp = self.actor.sample(next_obs)
            qa = self.q1_target(torch.cat([next_obs, next_action], dim=-1))
            qb = self.q2_target(torch.cat([next_obs, next_action], dim=-1))
            soft_q = torch.minimum(qa, qb) - self.temperature * next_logp
            return reward - self.lagrange * cost + self.cfg.gamma * (1.0 - done) * soft_q

    def actor_objective(self, obs: torch.Tensor) -> torch.Tensor:
        action, logp = self.actor.sample(obs)
        qa = self.q1(torch.cat([obs, action], dim=-1))
        qb = self.q2(torch.cat([obs, action], dim=-1))
        return (self.temperature * logp - torch.minimum(qa, qb)).mean()

    def temperature_objective(self, obs: torch.Tensor) -> torch.Tensor:
        _, logp = self.actor.sample(obs)
        return -(self.log_temperature * (logp + self.cfg.target_entropy).detach()).mean()

    @torch.no_grad()
    def dual_update(self, estimated_discounted_cost: float, budget: float) -> float:
        updated = self.lagrange + self.cfg.lagrange_step_size * (estimated_discounted_cost - budget)
        self.lagrange.copy_(torch.clamp(updated, min=0.0))
        return float(self.lagrange.item())

    @torch.no_grad()
    def soft_update_targets(self) -> None:
        for src, dst in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
            for p, p_t in zip(src.parameters(), dst.parameters()):
                p_t.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p)
