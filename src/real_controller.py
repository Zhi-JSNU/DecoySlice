# src/real_controller.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional

import numpy as np
from src.utils import clip


@dataclass
class RuleControllerCfg:
    alpha_base: float = 0.05
    alpha_gain_I: float = 0.65
    alpha_gain_U: float = 0.35
    theta_base: float = 0.08
    theta_gain_I: float = 0.55
    eta_base: float = 0.10
    eta_gain_I: float = 0.45


class RuleBasedController:
    def __init__(self, cfg: RuleControllerCfg):
        self.cfg = cfg

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        S, I, U, V = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        alpha = self.cfg.alpha_base + self.cfg.alpha_gain_I * I + self.cfg.alpha_gain_U * U
        theta = self.cfg.theta_base + self.cfg.theta_gain_I * I
        eta = self.cfg.eta_base + self.cfg.eta_gain_I * I
        return float(clip(alpha, 0.0, 1.0)), float(clip(theta, 0.0, 1.0)), float(clip(eta, 0.0, 1.0))


@dataclass
class ThresholdLimitingControllerCfg:
    """Mechanism-equivalent threshold-limiting baseline (from legacy real baselines)."""
    risk: str = "I"
    th1: float = 0.08
    th2: float = 0.18
    theta_low: float = 0.0
    theta_mid: float = 0.66
    theta_high: float = 1.0
    eta: float = 0.0


class ThresholdLimitingController:
    def __init__(self, cfg: ThresholdLimitingControllerCfg):
        self.cfg = cfg

    def _risk(self, obs: np.ndarray) -> float:
        I = float(obs[1])
        Bslice = float(obs[4])
        if self.cfg.risk == "bw":
            return float(clip(Bslice, 0.0, 1.0))
        if self.cfg.risk == "I_plus_bw":
            return float(clip(0.6 * I + 0.4 * Bslice, 0.0, 1.0))
        return float(clip(I, 0.0, 1.0))

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        _ = t
        r = self._risk(obs)
        if r < self.cfg.th1:
            theta = self.cfg.theta_low
        elif r < self.cfg.th2:
            theta = self.cfg.theta_mid
        else:
            theta = self.cfg.theta_high
        # Keep legacy semantics: no redirect/non-decoy (alpha=0), thresholded theta, fixed eta.
        return (0.0, float(clip(theta, 0.0, 1.0)), float(clip(self.cfg.eta, 0.0, 1.0)))


@dataclass
class StaticHoneypotControllerCfg:
    """Mechanism-equivalent static-honeypot baseline (legacy static_rl)."""
    alpha: float = 0.25
    theta: float = 0.0
    eta: float = 0.0


class StaticHoneypotController:
    def __init__(self, cfg: StaticHoneypotControllerCfg):
        self.cfg = cfg

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        _ = obs
        _ = t
        return (
            float(clip(self.cfg.alpha, 0.0, 1.0)),
            float(clip(self.cfg.theta, 0.0, 1.0)),
            float(clip(self.cfg.eta, 0.0, 1.0)),
        )


@dataclass
class ElasticSliceControllerCfg:
    """Mechanism-equivalent elastic-slice baseline (legacy run_baselines_real)."""
    bw_hot_th: float = 0.35
    alpha_base: float = 0.05
    alpha_gain: float = 1.4
    alpha_max: float = 1.0
    theta: float = 0.0
    eta: float = 0.0


class ElasticSliceController:
    def __init__(self, cfg: ElasticSliceControllerCfg):
        self.cfg = cfg

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        _ = t
        Bslice = float(obs[4])  # keep same Bslice proxy semantics as legacy baseline
        x = max(0.0, Bslice - float(self.cfg.bw_hot_th))
        alpha = float(self.cfg.alpha_base + self.cfg.alpha_gain * x)
        alpha = float(min(float(self.cfg.alpha_max), alpha))
        return (
            float(clip(alpha, 0.0, 1.0)),
            float(clip(self.cfg.theta, 0.0, 1.0)),
            float(clip(self.cfg.eta, 0.0, 1.0)),
        )


@dataclass
class AgentControllerCfg:
    model_path: str = "model/agent.pt"
    device: str = "cpu"
    deterministic: bool = True

    alpha_levels: Optional[tuple[float, ...]] = None
    alpha_thresholds: Optional[tuple[float, ...]] = None
    theta_levels: Optional[tuple[float, ...]] = None
    theta_thresholds: Optional[tuple[float, ...]] = None
    eta_levels: Optional[tuple[float, ...]] = None
    eta_thresholds: Optional[tuple[float, ...]] = None

    ema: float = 0.0

    # ===== ③: throttle_only =====
    force_alpha_zero: bool = False

    # ===== ②: online fine-tune switch =====
    online_enable: bool = False
    online_buffer_size: int = 50000
    online_warmup_steps: int = 200
    online_batch_size: int = 256
    online_update_every: int = 20
    online_updates_per_step: int = 1
    online_cost_limit: float = 0.0
    # 在线阶段仅冻结 actor 参数更新（SacCfg.freeze_actor）
    freeze_actor_online: bool = False


class AgentController:
    def __init__(self, cfg: AgentControllerCfg, obs_dim: int = 8, act_dim: int = 3):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self._agent = None
        self._a_prev: Optional[np.ndarray] = None

        import torch  # noqa
        from src.sac_lagrangian import SacLagrangian, SacCfg, ReplayBuffer  # noqa

        self.torch = torch
        self.SacLagrangian = SacLagrangian
        self.SacCfg = SacCfg
        self.ReplayBuffer = ReplayBuffer

        self._load()

    @staticmethod
    def _discretize(x: float, levels: Optional[tuple[float, ...]], thresholds: Optional[tuple[float, ...]]) -> float:
        if not levels or not thresholds:
            return float(x)
        if len(levels) != (len(thresholds) + 1):
            return float(x)
        for i, th in enumerate(thresholds):
            if x < th:
                return float(levels[i])
        return float(levels[-1])

    def _postprocess(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(a.astype(np.float32), 0.0, 1.0)

        a0 = self._discretize(float(a[0]), self.cfg.alpha_levels, self.cfg.alpha_thresholds)
        a1 = self._discretize(float(a[1]), self.cfg.theta_levels, self.cfg.theta_thresholds)
        a2 = self._discretize(float(a[2]), self.cfg.eta_levels, self.cfg.eta_thresholds)
        a = np.array([a0, a1, a2], dtype=np.float32)

        if self.cfg.ema and self.cfg.ema > 0:
            if self._a_prev is None:
                self._a_prev = a
            else:
                k = float(self.cfg.ema)
                self._a_prev = (1.0 - k) * self._a_prev + k * a
            a = self._a_prev

        return a

    def _default_sac_cfg(self):
        # 推理/在线更新都用这个 cfg；是否 use_lagrangian 由 pt 决定（训练时定）
        return self.SacCfg(
            gamma=0.99,
            tau=0.005,
            lr_actor=3e-4,
            lr_critic=3e-4,
            lr_alpha=3e-4,
            lr_lambda=1e-3,
            target_entropy=-float(self.act_dim),
            grad_clip=5.0,
            use_lagrangian=True,
            freeze_actor=bool(self.cfg.freeze_actor_online),
        )

    def _load(self):
        torch = self.torch
        device = torch.device(self.cfg.device)

        agent = self.SacLagrangian(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            cfg=self._default_sac_cfg(),
            device=str(device),
        )

        ckpt = torch.load(self.cfg.model_path, map_location=device)

        if isinstance(ckpt, dict) and "actor" in ckpt:
            agent.actor.load_state_dict(ckpt["actor"])
            if "q1" in ckpt:
                agent.q1.load_state_dict(ckpt["q1"])
            if "q2" in ckpt:
                agent.q2.load_state_dict(ckpt["q2"])
            if "q1_t" in ckpt:
                agent.q1_t.load_state_dict(ckpt["q1_t"])
            if "q2_t" in ckpt:
                agent.q2_t.load_state_dict(ckpt["q2_t"])
            if "log_alpha" in ckpt:
                try:
                    agent.log_alpha.data.copy_(ckpt["log_alpha"].to(device))
                except Exception:
                    pass
            if "lambda_c" in ckpt:
                try:
                    agent.lambda_c.data.copy_(ckpt["lambda_c"].to(device))
                except Exception:
                    pass
        else:
            agent.actor.load_state_dict(ckpt)

        agent.actor.eval()
        self._agent = agent

        # online buffer
        self._online_step = 0
        self._online_buf = None
        if bool(self.cfg.online_enable):
            self._online_buf = self.ReplayBuffer(self.obs_dim, self.act_dim, int(self.cfg.online_buffer_size))

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        a = self._agent.act(obs, deterministic=bool(self.cfg.deterministic))
        a = self._postprocess(np.asarray(a))

        alpha, theta, eta = float(a[0]), float(a[1]), float(a[2])
        if bool(self.cfg.force_alpha_zero):
            alpha = 0.0
        return float(clip(alpha, 0.0, 1.0)), float(clip(theta, 0.0, 1.0)), float(clip(eta, 0.0, 1.0))

    def act_raw_deterministic(self, obs: np.ndarray) -> np.ndarray:
        """Gaussian policy output in [0,1]^3 before discretize/EMA (for drift logging)."""
        return np.asarray(self._agent.act(np.asarray(obs, dtype=np.float32), deterministic=True), dtype=np.float32)

    def online_push_and_update(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        reward: float,
        cost: float,
        nxt: np.ndarray,
        done: float,
    ) -> Optional[Dict[str, float]]:
        if not bool(self.cfg.online_enable) or self._online_buf is None:
            return None

        self._online_buf.add(obs, act, float(reward), float(cost), nxt, float(done))
        self._online_step += 1

        if self._online_step < int(self.cfg.online_warmup_steps):
            return None
        if (self._online_step % int(self.cfg.online_update_every)) != 0:
            return None

        batch = int(self.cfg.online_batch_size)
        upd = int(self.cfg.online_updates_per_step)

        out: Dict[str, float] = {}
        for _ in range(upd):
            if self._online_buf.len < batch:
                break
            info = self._agent.update(self._online_buf.sample(batch), cost_limit=float(self.cfg.online_cost_limit))
            if info:
                out.update({k: float(v) for k, v in info.items()})

        if out and "mean_cost" in out:
            lam = self._agent.update_lambda_on_policy(float(out["mean_cost"]), cost_limit=float(self.cfg.online_cost_limit))
            out["lambda_on_policy"] = float(lam)
        return out or None


@dataclass
class PaperHybridControllerCfg:
    """Hybrid wrapper for paper: RL proposal + measured-first governor."""
    agent: AgentControllerCfg = field(default_factory=AgentControllerCfg)
    rtt_guard_ms: float = 220.0
    success_guard_th: float = 0.90
    goodput_guard_ratio: float = 0.75
    alpha_cap_silent: float = 0.20
    alpha_cap_mitigate: float = 0.35
    alpha_dmax: float = 0.08
    theta_dmax: float = 0.10
    eta_dmax: float = 0.08
    protect_theta_floor: float = 0.35
    protect_eta_floor: float = 0.22
    cost_budget_soft: float = 0.70
    transition_steps: int = 6
    atk_pps_ref: float = 120.0
    risk_I_ref: float = 0.10
    risk_I_span: float = 0.20
    risk_U_ref: float = 0.05
    risk_U_span: float = 0.15


class PaperHybridController:
    """Effect-first paper controller: preserve throughput, reduce spikes/drift."""

    def __init__(self, cfg: PaperHybridControllerCfg):
        self.cfg = cfg
        self._agent_ctrl = AgentController(cfg.agent)
        # Keep direct _agent handle for existing drift checkpoint path.
        self._agent = self._agent_ctrl._agent
        self._prev_action = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._prev_stage = "silent"
        self._stage_age = 0

    @staticmethod
    def _bounded_step(cur: float, prev: float, max_delta: float) -> float:
        lo = float(prev) - float(max_delta)
        hi = float(prev) + float(max_delta)
        return float(clip(cur, lo, hi))

    def _transition_mix(self, target: np.ndarray, stage: str) -> np.ndarray:
        s = str(stage or "silent").strip().lower()
        if s != self._prev_stage:
            self._prev_stage = s
            self._stage_age = 0
        else:
            self._stage_age += 1
        steps = max(1, int(self.cfg.transition_steps))
        mix = float(min(1.0, float(self._stage_age) / float(steps)))
        return (1.0 - mix) * self._prev_action + mix * target

    def act(
        self,
        obs: np.ndarray,
        t: float = 0.0,
        est: Optional[Dict[str, Any]] = None,
        delta: Optional[float] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        _ = delta
        est = est or {}
        metrics = metrics or {}
        alpha_rl, theta_rl, eta_rl = self._agent_ctrl.act(obs, t)
        alpha, theta, eta = float(alpha_rl), float(theta_rl), float(eta_rl)

        stage = str(est.get("stage", est.get("e_stage", "silent"))).strip().lower()
        biz_rtt_p95_ms = float(max(0.0, metrics.get("m_biz_rtt_p95_ms", metrics.get("biz_rtt_p95_ms", 0.0))))
        biz_success_rate = float(clip(metrics.get("m_biz_success_rate", metrics.get("biz_success_rate", 1.0)), 0.0, 1.0))
        e_cmec = float(clip(est.get("e_Cmec", obs[5] if len(obs) > 5 else 0.0), 0.0, 2.0))
        m_atk_pps = float(max(0.0, metrics.get("m_atk_pps", metrics.get("atk_pps", 0.0))))
        e_I = float(clip(est.get("e_I", est.get("I", obs[1] if len(obs) > 1 else 0.0)), 0.0, 1.0))
        e_U = float(clip(est.get("e_U", est.get("U", obs[2] if len(obs) > 2 else 0.0)), 0.0, 1.0))

        # Phase caps for decoy intensity.
        if stage == "silent":
            alpha = min(alpha, float(self.cfg.alpha_cap_silent))
        if stage == "mitigate":
            alpha = min(alpha, float(self.cfg.alpha_cap_mitigate))

        # Business governor.
        if biz_rtt_p95_ms > float(self.cfg.rtt_guard_ms):
            alpha *= 0.72
            theta = max(theta, float(self.cfg.protect_theta_floor))
            eta = max(eta, float(self.cfg.protect_eta_floor))
        if biz_success_rate < float(self.cfg.success_guard_th):
            alpha *= 0.80
            theta = max(theta, float(self.cfg.protect_theta_floor))
            eta = max(eta, float(self.cfg.protect_eta_floor))

        if e_cmec > float(self.cfg.cost_budget_soft):
            theta = min(theta, float(self._prev_action[1]) + 0.04)
            eta = min(eta, float(self._prev_action[2]) + 0.03)

        # High-risk phase boost (decoy + suppression).
        risk = max(
            float(clip((e_I - float(self.cfg.risk_I_ref)) / max(1e-6, float(self.cfg.risk_I_span)), 0.0, 1.0)),
            float(clip((e_U - float(self.cfg.risk_U_ref)) / max(1e-6, float(self.cfg.risk_U_span)), 0.0, 1.0)),
            float(clip(m_atk_pps / max(1e-6, float(self.cfg.atk_pps_ref)), 0.0, 1.0)),
        )
        if stage == "flood":
            risk = max(risk, float(clip(risk + 0.08, 0.0, 1.0)))
        if risk > 0.6:
            alpha = min(alpha, 0.45)
            theta = max(theta, 0.45 + 0.35 * risk)
            eta = max(eta, 0.25 + 0.25 * risk)

        target = np.array(
            [
                float(clip(alpha, 0.0, 1.0)),
                float(clip(theta, 0.0, 1.0)),
                float(clip(eta, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        mixed = self._transition_mix(target=target, stage=stage)

        alpha_o = self._bounded_step(float(mixed[0]), float(self._prev_action[0]), float(self.cfg.alpha_dmax))
        theta_o = self._bounded_step(float(mixed[1]), float(self._prev_action[1]), float(self.cfg.theta_dmax))
        eta_o = self._bounded_step(float(mixed[2]), float(self._prev_action[2]), float(self.cfg.eta_dmax))

        out = np.array(
            [float(clip(alpha_o, 0.0, 1.0)), float(clip(theta_o, 0.0, 1.0)), float(clip(eta_o, 0.0, 1.0))],
            dtype=np.float32,
        )
        self._prev_action = out
        return float(out[0]), float(out[1]), float(out[2])

    def act_raw_deterministic(self, obs: np.ndarray) -> np.ndarray:
        return self._agent_ctrl.act_raw_deterministic(obs)

    def online_push_and_update(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        reward: float,
        cost: float,
        nxt: np.ndarray,
        done: float,
    ) -> Optional[Dict[str, float]]:
        return self._agent_ctrl.online_push_and_update(obs, act, reward, cost, nxt, done)


@dataclass
class AADSNonDecoyControllerCfg:
    # RL proposal head (reuse existing actor skeleton)
    model_path: str = "model/agent.pt"
    device: str = "cpu"
    deterministic: bool = True
    blend_rl: float = 0.35

    # Optional estimated risk signal
    use_estimated_I: bool = False
    est_I_gain_theta: float = 0.20
    est_I_gain_eta: float = 0.12

    # Safety bounds and bounded-change filter
    theta_min: float = 0.0
    theta_max: float = 1.0
    eta_min: float = 0.0
    eta_max: float = 1.0
    d_theta_max: float = 0.12
    d_eta_max: float = 0.10
    filter_ema: float = 0.25

    # SLA protection envelope
    sla_success_protect_th: float = 0.90
    sla_rtt_p95_protect_ms: float = 220.0
    protect_theta_floor: float = 0.55
    protect_eta_floor: float = 0.40

    # Phase-aware gating
    use_phase_gating: bool = True
    phase_theta_floor_silent: float = 0.05
    phase_eta_floor_silent: float = 0.03
    phase_theta_floor_flood: float = 0.35
    phase_eta_floor_flood: float = 0.25
    phase_theta_floor_mitigate: float = 0.15
    phase_eta_floor_mitigate: float = 0.10
    release_rate_theta: float = 0.06
    release_rate_eta: float = 0.05

    # Measured-driven shaping scales
    rtt_target_ms: float = 180.0
    atk_pps_ref: float = 120.0
    goodput_ref_bps: float = 120000.0

    # 3-main + 2-aux reward weights
    w_avail: float = 3.0
    w_delay: float = 2.2
    w_resource: float = 1.2
    w_goodput: float = 0.8
    w_smooth: float = 0.35

    # Online update switch (reuse SAC update pipeline)
    online_enable: bool = False
    online_buffer_size: int = 50000
    online_warmup_steps: int = 200
    online_batch_size: int = 256
    online_update_every: int = 20
    online_updates_per_step: int = 1
    online_cost_limit: float = 0.0
    freeze_actor_online: bool = True


class AADSNonDecoyController:
    """AADS-inspired constrained non-decoy controller.

    Core mechanism:
      - non-decoy hard constraint (alpha == 0)
      - measured-first, SLA-aware gating
      - constrained action filter on theta/eta
    """

    def __init__(self, cfg: AADSNonDecoyControllerCfg, obs_dim: int = 8, act_dim: int = 3):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self._agent = None
        self._theta_prev = 0.0
        self._eta_prev = 0.0
        self._a_prev: Optional[np.ndarray] = None
        self._reward_prev_act: Optional[np.ndarray] = None

        import torch  # noqa
        from src.sac_lagrangian import SacLagrangian, SacCfg, ReplayBuffer  # noqa

        self.torch = torch
        self.SacLagrangian = SacLagrangian
        self.SacCfg = SacCfg
        self.ReplayBuffer = ReplayBuffer
        self._load()

    def _default_sac_cfg(self):
        return self.SacCfg(
            gamma=0.99,
            tau=0.005,
            lr_actor=3e-4,
            lr_critic=3e-4,
            lr_alpha=3e-4,
            lr_lambda=1e-3,
            target_entropy=-float(self.act_dim),
            grad_clip=5.0,
            use_lagrangian=True,
            freeze_actor=bool(self.cfg.freeze_actor_online),
        )

    def _load(self):
        torch = self.torch
        device = torch.device(self.cfg.device)
        agent = self.SacLagrangian(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            cfg=self._default_sac_cfg(),
            device=str(device),
        )
        ckpt = torch.load(self.cfg.model_path, map_location=device)
        if isinstance(ckpt, dict) and "actor" in ckpt:
            agent.actor.load_state_dict(ckpt["actor"])
            if "q1" in ckpt:
                agent.q1.load_state_dict(ckpt["q1"])
            if "q2" in ckpt:
                agent.q2.load_state_dict(ckpt["q2"])
            if "q1_t" in ckpt:
                agent.q1_t.load_state_dict(ckpt["q1_t"])
            if "q2_t" in ckpt:
                agent.q2_t.load_state_dict(ckpt["q2_t"])
            if "log_alpha" in ckpt:
                try:
                    agent.log_alpha.data.copy_(ckpt["log_alpha"].to(device))
                except Exception:
                    pass
            if "lambda_c" in ckpt:
                try:
                    agent.lambda_c.data.copy_(ckpt["lambda_c"].to(device))
                except Exception:
                    pass
        else:
            agent.actor.load_state_dict(ckpt)
        agent.actor.eval()
        self._agent = agent

        self._online_step = 0
        self._online_buf = None
        if bool(self.cfg.online_enable):
            self._online_buf = self.ReplayBuffer(self.obs_dim, self.act_dim, int(self.cfg.online_buffer_size))

    @staticmethod
    def _norm_rtt_delay(rtt_p95_ms: float, target_ms: float) -> float:
        if target_ms <= 1e-6:
            return 0.0
        return float(max(0.0, (float(rtt_p95_ms) - float(target_ms)) / float(target_ms)))

    def _phase_floors(self, stage: str) -> tuple[float, float]:
        s = str(stage or "").strip().lower()
        if not bool(self.cfg.use_phase_gating):
            return (0.0, 0.0)
        if s == "flood":
            return (float(self.cfg.phase_theta_floor_flood), float(self.cfg.phase_eta_floor_flood))
        if s == "mitigate":
            return (float(self.cfg.phase_theta_floor_mitigate), float(self.cfg.phase_eta_floor_mitigate))
        return (float(self.cfg.phase_theta_floor_silent), float(self.cfg.phase_eta_floor_silent))

    @staticmethod
    def _bounded_step(cur: float, prev: float, max_delta: float) -> float:
        lo = float(prev) - float(max_delta)
        hi = float(prev) + float(max_delta)
        return float(clip(cur, lo, hi))

    def _measured_targets(
        self,
        metrics: Dict[str, Any],
        stage: str,
        est_I: Optional[float],
    ) -> tuple[float, float, bool]:
        sr = float(clip(metrics.get("m_biz_success_rate", metrics.get("biz_success_rate", 1.0)), 0.0, 1.0))
        gp = float(max(0.0, metrics.get("m_biz_goodput_bps", metrics.get("biz_goodput_bps", 0.0))))
        rtt = float(max(0.0, metrics.get("m_biz_rtt_p95_ms", metrics.get("biz_rtt_p95_ms", 0.0))))
        cpu = float(clip(metrics.get("m_cpu", metrics.get("cpu", 0.0)), 0.0, 2.0)) / 2.0
        bw = float(clip(metrics.get("m_bw", metrics.get("bw", 0.0)), 0.0, 1.0))
        atk = float(max(0.0, metrics.get("m_atk_pps", metrics.get("atk_pps", 0.0))))

        outage = 1.0 - sr
        delay_excess = self._norm_rtt_delay(rtt, float(self.cfg.rtt_target_ms))
        atk_norm = float(clip(atk / max(1e-6, float(self.cfg.atk_pps_ref)), 0.0, 2.0))
        gp_norm = float(clip(gp / max(1e-6, float(self.cfg.goodput_ref_bps)), 0.0, 1.2))
        gp_loss = float(max(0.0, 1.0 - gp_norm))
        bw_pressure = float(clip(1.0 - bw, 0.0, 1.0))

        theta_target = 0.12 + 0.75 * outage + 0.45 * delay_excess + 0.28 * atk_norm + 0.18 * bw_pressure
        eta_target = 0.08 + 0.52 * outage + 0.35 * delay_excess + 0.24 * gp_loss + 0.10 * cpu

        if bool(self.cfg.use_estimated_I) and est_I is not None:
            ei = float(clip(est_I, 0.0, 1.0))
            theta_target += float(self.cfg.est_I_gain_theta) * ei
            eta_target += float(self.cfg.est_I_gain_eta) * ei

        phase_theta_floor, phase_eta_floor = self._phase_floors(stage=stage)
        theta_target = max(theta_target, phase_theta_floor)
        eta_target = max(eta_target, phase_eta_floor)

        in_protect = (sr < float(self.cfg.sla_success_protect_th)) or (
            rtt > float(self.cfg.sla_rtt_p95_protect_ms)
        )
        if in_protect:
            theta_target = max(theta_target, float(self.cfg.protect_theta_floor))
            eta_target = max(eta_target, float(self.cfg.protect_eta_floor))

        return (float(theta_target), float(eta_target), bool(in_protect))

    def _filter_actions(
        self,
        theta_cmd: float,
        eta_cmd: float,
        stage: str,
        in_protect: bool,
    ) -> tuple[float, float]:
        theta = float(theta_cmd)
        eta = float(eta_cmd)

        if (str(stage).lower() == "mitigate") and (not in_protect):
            theta = max(theta - float(self.cfg.release_rate_theta), float(self.cfg.phase_theta_floor_mitigate))
            eta = max(eta - float(self.cfg.release_rate_eta), float(self.cfg.phase_eta_floor_mitigate))

        theta = float(clip(theta, float(self.cfg.theta_min), float(self.cfg.theta_max)))
        eta = float(clip(eta, float(self.cfg.eta_min), float(self.cfg.eta_max)))

        theta = self._bounded_step(theta, self._theta_prev, float(self.cfg.d_theta_max))
        eta = self._bounded_step(eta, self._eta_prev, float(self.cfg.d_eta_max))

        if float(self.cfg.filter_ema) > 0.0:
            if self._a_prev is None:
                self._a_prev = np.array([theta, eta], dtype=np.float32)
            else:
                k = float(self.cfg.filter_ema)
                self._a_prev = (1.0 - k) * self._a_prev + k * np.array([theta, eta], dtype=np.float32)
            theta, eta = float(self._a_prev[0]), float(self._a_prev[1])

        theta = float(clip(theta, float(self.cfg.theta_min), float(self.cfg.theta_max)))
        eta = float(clip(eta, float(self.cfg.eta_min), float(self.cfg.eta_max)))
        return theta, eta

    def act(
        self,
        obs: np.ndarray,
        t: float = 0.0,
        est: Optional[Dict[str, Any]] = None,
        delta: Optional[float] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        _ = t
        _ = delta
        est = est or {}
        metrics = metrics or {}

        a = np.asarray(self._agent.act(np.asarray(obs, dtype=np.float32), deterministic=bool(self.cfg.deterministic)), dtype=np.float32)
        theta_rl = float(clip(a[1], 0.0, 1.0))
        eta_rl = float(clip(a[2], 0.0, 1.0))

        stage = str(est.get("stage", est.get("e_stage", "silent")))
        est_I = est.get("I", est.get("e_I", None))
        theta_meas, eta_meas, in_protect = self._measured_targets(metrics=metrics, stage=stage, est_I=est_I)

        k = float(clip(self.cfg.blend_rl, 0.0, 1.0))
        theta_cmd = k * theta_rl + (1.0 - k) * theta_meas
        eta_cmd = k * eta_rl + (1.0 - k) * eta_meas
        theta, eta = self._filter_actions(theta_cmd=theta_cmd, eta_cmd=eta_cmd, stage=stage, in_protect=in_protect)

        self._theta_prev = float(theta)
        self._eta_prev = float(eta)
        return 0.0, float(theta), float(eta)

    def act_raw_deterministic(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self._agent.act(np.asarray(obs, dtype=np.float32), deterministic=True), dtype=np.float32)

    def compute_transition_reward(
        self,
        metrics: Dict[str, Any],
        act: np.ndarray,
    ) -> tuple[float, float]:
        theta = float(act[1])
        eta = float(act[2])
        sr = float(clip(metrics.get("m_biz_success_rate", metrics.get("biz_success_rate", 1.0)), 0.0, 1.0))
        gp = float(max(0.0, metrics.get("m_biz_goodput_bps", metrics.get("biz_goodput_bps", 0.0))))
        rtt = float(max(0.0, metrics.get("m_biz_rtt_p95_ms", metrics.get("biz_rtt_p95_ms", 0.0))))
        cpu = float(clip(metrics.get("m_cpu", metrics.get("cpu", 0.0)), 0.0, 2.0))

        l_avail = 1.0 - sr
        l_delay = self._norm_rtt_delay(rtt, float(self.cfg.rtt_target_ms))
        l_resource = 0.5 * cpu + 0.5 * (theta * theta + eta * eta)
        g_goodput = float(clip(gp / max(1e-6, float(self.cfg.goodput_ref_bps)), 0.0, 1.2))

        l_smooth = 0.0
        if self._reward_prev_act is not None:
            l_smooth = abs(theta - float(self._reward_prev_act[1])) + abs(eta - float(self._reward_prev_act[2]))
        self._reward_prev_act = np.asarray(act, dtype=np.float32)

        reward = (
            -float(self.cfg.w_avail) * l_avail
            -float(self.cfg.w_delay) * l_delay
            -float(self.cfg.w_resource) * l_resource
            +float(self.cfg.w_goodput) * g_goodput
            -float(self.cfg.w_smooth) * l_smooth
        )
        cost = float(max(0.0, cpu - 1.0))
        return float(reward), cost

    def online_push_and_update(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        reward: float,
        cost: float,
        nxt: np.ndarray,
        done: float,
    ) -> Optional[Dict[str, float]]:
        if not bool(self.cfg.online_enable) or self._online_buf is None:
            return None

        self._online_buf.add(obs, act, float(reward), float(cost), nxt, float(done))
        self._online_step += 1

        if self._online_step < int(self.cfg.online_warmup_steps):
            return None
        if (self._online_step % int(self.cfg.online_update_every)) != 0:
            return None

        batch = int(self.cfg.online_batch_size)
        upd = int(self.cfg.online_updates_per_step)
        out: Dict[str, float] = {}
        for _ in range(upd):
            if self._online_buf.len < batch:
                break
            info = self._agent.update(self._online_buf.sample(batch), cost_limit=float(self.cfg.online_cost_limit))
            if info:
                out.update({k: float(v) for k, v in info.items()})
        if out and "mean_cost" in out:
            lam = self._agent.update_lambda_on_policy(float(out["mean_cost"]), cost_limit=float(self.cfg.online_cost_limit))
            out["lambda_on_policy"] = float(lam)
        return out or None


@dataclass
class MpcPredictiveControllerCfg:
    """MPC-inspired receding-horizon baseline (Fryganiotis et al., IEEE Network 2025 — control paradigm only).

    Disturbance: persistence forecast on m_atk_pps over horizon H (a_hat[k]=a_t).
    Surrogate: affine in (theta-theta_anchor), (eta-eta_anchor), scaled by forecasted attack level
    via atk_n=min(a_hat/atk_ref_pps, cap); additive attack load uses atk_n (not a_hat-a_t, which is 0 under persistence).
    """

    horizon: int = 3
    atk_ref_pps: float = 120.0
    theta_levels: tuple[float, ...] = (0.25, 0.5, 0.75)
    eta_levels: tuple[float, ...] = (0.25, 0.5, 0.75)
    d_theta_max: float = 0.30
    d_eta_max: float = 0.30
    biz_success_sla: float = 0.90
    app_rtt_sla_ms: float = 200.0
    w_outage: float = 3.0
    w_latency: float = 0.02
    w_cpu: float = 1.0
    w_switch: float = 0.5
    # Surrogate: r_hat (ms), s_hat [0,1], c_hat (CPU scale)
    gamma_theta: float = -35.0
    gamma_eta: float = -28.0
    gamma_a: float = 0.015
    sigma_theta: float = 0.10
    sigma_eta: float = 0.08
    sigma_a: float = -0.0004
    kappa_theta: float = 0.12
    kappa_eta: float = 0.10
    kappa_a: float = 0.0008
    r_hat_clip_max_ms: float = 8000.0
    c_hat_clip_max: float = 2.5


class MpcPredictiveController:
    """Receding-horizon explicit optimization over discrete (theta, eta); alpha fixed at 0."""

    def __init__(self, cfg: MpcPredictiveControllerCfg):
        self.cfg = cfg
        self._theta_prev: float = 0.0
        self._eta_prev: float = 0.0

    def _surrogate_step(
        self,
        r_t: float,
        s_t: float,
        c_t: float,
        a_t: float,
        theta_anchor: float,
        eta_anchor: float,
        theta_k: float,
        eta_k: float,
        a_hat: float,
    ) -> tuple[float, float, float]:
        _ = a_t  # measured attack at decision time; persistence uses a_hat (same value) in caller
        dt = float(theta_k) - float(theta_anchor)
        de = float(eta_k) - float(eta_anchor)
        ref = max(float(self.cfg.atk_ref_pps), 1e-6)
        atk_n = min(max(float(a_hat), 0.0) / ref, 3.0)
        # Forecast enters: (1) scales mitigation sensitivity; (2) additive load vs nominal (atk_n=0 → no extra load)
        atk_f = 1.0 + atk_n
        r_hat = float(
            clip(
                r_t
                + atk_f * (float(self.cfg.gamma_theta) * dt + float(self.cfg.gamma_eta) * de)
                + float(self.cfg.gamma_a) * atk_n,
                0.0,
                float(self.cfg.r_hat_clip_max_ms),
            )
        )
        s_hat = float(
            clip(
                s_t
                + atk_f * (float(self.cfg.sigma_theta) * dt + float(self.cfg.sigma_eta) * de)
                + float(self.cfg.sigma_a) * atk_n,
                0.0,
                1.0,
            )
        )
        c_hat = float(
            clip(
                c_t
                + atk_f * (float(self.cfg.kappa_theta) * dt + float(self.cfg.kappa_eta) * de)
                + float(self.cfg.kappa_a) * atk_n,
                0.0,
                float(self.cfg.c_hat_clip_max),
            )
        )
        return r_hat, s_hat, c_hat

    def _step_cost(
        self,
        r_t: float,
        s_t: float,
        c_t: float,
        a_t: float,
        theta_anchor: float,
        eta_anchor: float,
        theta_k: float,
        eta_k: float,
        a_hat: float,
        prev_theta: float,
        prev_eta: float,
    ) -> float:
        r_hat, s_hat, c_hat = self._surrogate_step(
            r_t, s_t, c_t, a_t, theta_anchor, eta_anchor, theta_k, eta_k, a_hat
        )
        outage = float(max(0.0, float(self.cfg.biz_success_sla) - s_hat))
        lat = float(max(0.0, r_hat - float(self.cfg.app_rtt_sla_ms)))
        sw = abs(float(theta_k) - float(prev_theta)) + abs(float(eta_k) - float(prev_eta))
        return (
            float(self.cfg.w_outage) * outage
            + float(self.cfg.w_latency) * lat
            + float(self.cfg.w_cpu) * c_hat
            + float(self.cfg.w_switch) * sw
        )

    def _enumerate_sequences(self) -> list[tuple[tuple[float, float], ...]]:
        H = int(self.cfg.horizon)
        if H <= 0:
            H = 3
        th_lv = tuple(float(x) for x in self.cfg.theta_levels)
        et_lv = tuple(float(x) for x in self.cfg.eta_levels)
        dtm = float(self.cfg.d_theta_max)
        dem = float(self.cfg.d_eta_max)
        eps = 1e-9

        def neighbors(prev_th: float, prev_et: float) -> list[tuple[float, float]]:
            out: list[tuple[float, float]] = []
            for th in th_lv:
                if abs(th - prev_th) > dtm + eps:
                    continue
                for et in et_lv:
                    if abs(et - prev_et) > dem + eps:
                        continue
                    out.append((th, et))
            return out

        sequences: list[tuple[tuple[float, float], ...]] = []

        def dfs(depth: int, prev_th: float, prev_et: float, path: list[tuple[float, float]]) -> None:
            if depth == H:
                sequences.append(tuple(path))
                return
            for th, et in neighbors(prev_th, prev_et):
                path.append((th, et))
                dfs(depth + 1, th, et, path)
                path.pop()

        th0, et0 = float(self._theta_prev), float(self._eta_prev)
        for th, et in neighbors(th0, et0):
            dfs(1, th, et, [(th, et)])
        return sequences

    def act(
        self,
        obs: np.ndarray,
        t: float = 0.0,
        est: Optional[Dict[str, Any]] = None,
        delta: Optional[float] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        _ = obs
        _ = t
        _ = est
        _ = delta
        metrics = metrics or {}

        a_t = float(max(0.0, metrics.get("m_atk_pps", metrics.get("atk_pps", 0.0))))
        r_t = float(max(0.0, metrics.get("m_app_rtt_p95_ms", metrics.get("app_rtt_p95_ms", 0.0))))
        s_t = float(clip(metrics.get("m_biz_success_rate", metrics.get("biz_success_rate", 1.0)), 0.0, 1.0))
        c_t = float(clip(metrics.get("m_cpu", metrics.get("cpu", 0.0)), 0.0, 2.0))

        theta_anchor = float(self._theta_prev)
        eta_anchor = float(self._eta_prev)
        H = int(self.cfg.horizon)
        if H <= 0:
            H = 3

        sequences = self._enumerate_sequences()
        if not sequences:
            th_star = float(clip(theta_anchor, 0.0, 1.0))
            et_star = float(clip(eta_anchor, 0.0, 1.0))
            return 0.0, th_star, et_star

        best_J = float("inf")
        best_seq: Optional[tuple[tuple[float, float], ...]] = None

        for seq in sequences:
            J = 0.0
            prev_th, prev_et = theta_anchor, eta_anchor
            for k in range(H):
                th_k, et_k = seq[k]
                a_hat = a_t  # persistence forecast: a_hat[t+k|t] = a_t
                J += self._step_cost(
                    r_t,
                    s_t,
                    c_t,
                    a_t,
                    theta_anchor,
                    eta_anchor,
                    th_k,
                    et_k,
                    a_hat,
                    prev_th,
                    prev_et,
                )
                prev_th, prev_et = th_k, et_k
            if J < best_J:
                best_J = J
                best_seq = seq

        assert best_seq is not None
        th_star, et_star = best_seq[0]
        self._theta_prev = float(th_star)
        self._eta_prev = float(et_star)
        return 0.0, float(th_star), float(et_star)


def build_controller(controller_cfg: Dict[str, Any]):
    mode = (controller_cfg or {}).get("mode", "rule_based")
    sub = (controller_cfg or {}).get(mode, {}) if isinstance(controller_cfg, dict) else {}

    if mode == "agent":
        extra: Dict[str, Any] = {}
        # 支持从 integration.controller 顶层直接传开关
        for k in [
            "alpha_levels",
            "alpha_thresholds",
            "theta_levels",
            "theta_thresholds",
            "eta_levels",
            "eta_thresholds",
            "ema",
            "force_alpha_zero",
            "online_enable",
            "online_buffer_size",
            "online_warmup_steps",
            "online_batch_size",
            "online_update_every",
            "online_updates_per_step",
            "online_cost_limit",
            "freeze_actor_online",
        ]:
            if k in (controller_cfg or {}):
                v = controller_cfg[k]
                if isinstance(v, list):
                    v = tuple(v)
                extra[k] = v

        if "risk_thresholds" in (controller_cfg or {}):
            rt = controller_cfg["risk_thresholds"]
            rt = tuple(rt) if isinstance(rt, list) else rt
            extra.setdefault("alpha_thresholds", rt)
            extra.setdefault("theta_thresholds", rt)
            extra.setdefault("eta_thresholds", rt)

        cfg = AgentControllerCfg(**sub, **extra)
        return AgentController(cfg)

    if mode == "paper_hybrid":
        sub_h: Dict[str, Any] = dict(sub) if isinstance(sub, dict) else {}
        sub_agent = sub_h.get("agent", {})
        if not isinstance(sub_agent, dict):
            sub_agent = {}

        # Allow reusing existing top-level controller options.
        for k in [
            "alpha_levels",
            "alpha_thresholds",
            "theta_levels",
            "theta_thresholds",
            "eta_levels",
            "eta_thresholds",
            "ema",
            "force_alpha_zero",
            "online_enable",
            "online_buffer_size",
            "online_warmup_steps",
            "online_batch_size",
            "online_update_every",
            "online_updates_per_step",
            "online_cost_limit",
            "freeze_actor_online",
        ]:
            if (k in (controller_cfg or {})) and (k not in sub_agent):
                sub_agent[k] = controller_cfg[k]

        if "risk_thresholds" in (controller_cfg or {}):
            rt = controller_cfg["risk_thresholds"]
            rt = tuple(rt) if isinstance(rt, list) else rt
            sub_agent.setdefault("alpha_thresholds", rt)
            sub_agent.setdefault("theta_thresholds", rt)
            sub_agent.setdefault("eta_thresholds", rt)

        for kk in ("alpha_levels", "alpha_thresholds", "theta_levels", "theta_thresholds", "eta_levels", "eta_thresholds"):
            if kk in sub_agent and isinstance(sub_agent[kk], list):
                sub_agent[kk] = tuple(sub_agent[kk])

        sub_h["agent"] = AgentControllerCfg(**sub_agent)
        cfg = PaperHybridControllerCfg(**sub_h)
        return PaperHybridController(cfg)

    if mode == "rule_based":
        cfg = RuleControllerCfg(**sub)
        return RuleBasedController(cfg)

    if mode == "threshold_limiting":
        cfg = ThresholdLimitingControllerCfg(**sub)
        return ThresholdLimitingController(cfg)

    if mode == "static_honeypot":
        cfg = StaticHoneypotControllerCfg(**sub)
        return StaticHoneypotController(cfg)

    if mode == "elastic_slice":
        cfg = ElasticSliceControllerCfg(**sub)
        return ElasticSliceController(cfg)

    if mode == "aads_nondecoy":
        cfg = AADSNonDecoyControllerCfg(**sub)
        return AADSNonDecoyController(cfg)

    if mode == "mpc_predictive":
        sub_mpc: Dict[str, Any] = dict(sub) if isinstance(sub, dict) else {}
        for key in ("theta_levels", "eta_levels"):
            if key in sub_mpc and isinstance(sub_mpc[key], list):
                sub_mpc[key] = tuple(float(x) for x in sub_mpc[key])
        cfg = MpcPredictiveControllerCfg(**sub_mpc)
        return MpcPredictiveController(cfg)

    raise ValueError(f"Unknown controller mode: {mode}")


