from __future__ import annotations

import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.utils import set_seed, ensure_dir, save_json, log
from src.dynamics import DynParams, Bounds
from src.env_cmdp import SliceCmdpEnv, ResourceModel
from src.ppo_lagrangian import PpoActorCritic, PpoCfg, compute_gae, dual_update_lambda

import torch
import torch.optim as optim


def build_two_stage_ddos(T: int, silent_frac: float, delta_silent: float, delta_flood: float) -> np.ndarray:
    n1 = int(max(0, min(T, round(float(silent_frac) * T))))
    out = np.empty((T,), dtype=np.float64)
    out[:n1] = float(delta_silent)
    out[n1:] = float(delta_flood)
    return out


def eval_paper_metrics(env: SliceCmdpEnv, delta_star: np.ndarray, policy: PpoActorCritic, device: str, qmax: float):
    obs = env.reset()
    I_list, Cmec_list, alpha_list, Lbw_list, Q_list = [], [], [], [], []

    with torch.no_grad():
        for k in range(len(delta_star)):
            d = float(delta_star[k])
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            a01, _logp, _v = policy.act(x, deterministic=True)
            act = a01.squeeze(0).cpu().numpy().astype(np.float32)

            obs, _r, _c, done, info = env.step(act, delta=d)

            # robust fetch
            Cmec = float(info.get("Cmec", obs[5]))
            Lbw = float(info.get("Lbw", obs[6]))
            Qlat = float(info.get("Qlat", obs[7]))
            alpha = float(info.get("alpha", act[0]))

            I_list.append(float(obs[1]))
            Cmec_list.append(Cmec)
            alpha_list.append(alpha)
            Lbw_list.append(Lbw)
            Q_list.append(Qlat)

            if done:
                break

    I = np.array(I_list, dtype=np.float64)
    Cmec = np.array(Cmec_list, dtype=np.float64)
    alpha = np.array(alpha_list, dtype=np.float64)
    Lbw = np.array(Lbw_list, dtype=np.float64)
    Q = np.array(Q_list, dtype=np.float64)

    A = float(np.mean(Q <= float(qmax)))
    Cmec_avg = float(np.mean(Cmec))
    max_I = float(np.max(I))
    avg_I = float(np.mean(I))
    B_avg = float(np.mean(alpha * (1.0 - Lbw)))
    return {"A": A, "Cmec_avg": Cmec_avg, "max_I": max_I, "B_avg": B_avg, "avg_I": avg_I}


def main():
    cfg = load_config(os.path.join(PROJECT_ROOT, "conf", "experiment.yaml"))
    raw = cfg.raw
    set_seed(int(raw["seed"]))

    out_dir = ensure_dir(os.path.join(cfg.paths.artifact_dir, "ppo"))
    log(f"[PPO] artifacts => {out_dir}")

    sim = raw["simulation"]
    step_sec = float(sim["step_sec"])
    horizon_sec = float(sim["horizon_sec"])
    T = int(horizon_sec / step_sec)

    init = sim["init_state"]
    init_state = np.array([init["S"], init["I"], init["U"], init["V"]], dtype=np.float64)

    p0 = sim["params"]
    p = DynParams(
        beta=float(p0["beta"]),
        mu=float(p0["mu"]),
        gamma=float(p0["gamma"]),
        phi=float(p0["phi"]),
        epsilon=float(p0["epsilon"]),
        lam=float(p0["lambda"]),
    )

    b0 = sim["bounds"]
    b = Bounds(
        delta_min=float(b0["delta_min"]),
        delta_max=float(b0["delta_max"]),
        alpha_min=float(b0["alpha_min"]),
        alpha_max=float(b0["alpha_max"]),
    )

    cmdp = raw["cmdp"]
    rm0 = cmdp["resource_model"]
    rm = ResourceModel(
        Cmax=float(rm0["Cmax"]),
        Cmec_alpha_w=float(rm0["Cmec_alpha_w"]),
        Cmec_eta_w=float(rm0["Cmec_eta_w"]),
        Bw_theta_w=float(rm0["Bw_theta_w"]),
        Qlat_I_w=float(rm0["Qlat_I_w"]),
        Qlat_Cmec_w=float(rm0["Qlat_Cmec_w"]),
        patch_rate=float(rm0.get("patch_rate", 1.0)),
        Cmec_patch_w=float(rm0.get("Cmec_patch_w", 0.8)),
    )
    reward_cfg = cmdp["reward"]
    qlat_max = float(reward_cfg["qlat_max"])

    env = SliceCmdpEnv(
        init_state=init_state,
        dyn_params=p,
        bounds=b,
        resource_model=rm,
        reward_cfg=reward_cfg,
        qlat_max=qlat_max,
        step_sec=step_sec,
        horizon_steps=T,
    )

    # same two-stage delta(t) as SAC pipeline
    silent_frac = float(raw.get("ddos", {}).get("silent_frac", 0.35))
    delta_silent = float(raw.get("ddos", {}).get("delta_silent", b.delta_min))
    delta_flood = float(raw.get("ddos", {}).get("delta_flood", b.delta_max))
    delta_star = build_two_stage_ddos(T, silent_frac, delta_silent, delta_flood)

    train = raw["rl"]["train"]
    episodes = min(int(train.get("episodes", 30)), 30)
    steps_per_episode = int(train.get("steps_per_episode", 800))
    total_steps = episodes * steps_per_episode

    device = "cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu"

    ppo_cfg = PpoCfg(
        gamma=float(train.get("gamma", 0.99)),
        lr=float(train.get("lr_actor", 3e-4)),
        clip_ratio=float(train.get("ppo_clip", 0.2)),
        epochs=int(train.get("ppo_epochs", 10)),
        minibatch=int(train.get("batch_size", 256)),
        max_grad_norm=float(train.get("grad_clip", 5.0)),
        vf_coef=float(train.get("ppo_vf_coef", 0.5)),
        ent_coef=float(train.get("ppo_ent_coef", 0.01)),
    )

    # ===== New: explicit cost of over-defending (ONLY for PPO/DQN, SAC unchanged) =====
    pen = train.get("penalty", {})
    wB = float(pen.get("wB", 0.35))          # penalize honeypot BW cost
    wa = float(pen.get("wa", 0.03))          # penalize alpha magnitude
    wt = float(pen.get("wt", 0.10))          # penalize theta magnitude
    we = float(pen.get("we", 0.15))          # penalize eta magnitude
    log(f"[PPO] penalty: wB={wB}, wa={wa}, wt={wt}, we={we}")

    ac = PpoActorCritic(obs_dim=8, act_dim=3).to(device)
    opt = optim.Adam(ac.parameters(), lr=ppo_cfg.lr)

    # Lagrange multiplier (fair with SAC)
    lam = 0.0
    lr_lambda = float(train.get("lr_lambda", 3e-4))
    cost_limit = float(train.get("cost_limit", 0.0))

    logs = {"episode_return": [], "episode_cost": [], "lambda": []}

    global_step = 0
    for ep in range(episodes):
        obs = env.reset()
        ep_ret = 0.0
        ep_cost_sum = 0.0

        # rollout buffers
        obs_buf = []
        act_buf = []
        logp_buf = []
        rew_buf = []
        done_buf = []
        val_buf = []

        for k in range(steps_per_episode):
            d = float(delta_star[k % len(delta_star)])

            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            a01, logp, v = ac.act(x, deterministic=False)
            act = a01.squeeze(0).detach().cpu().numpy().astype(np.float32)
            alpha, theta, eta = float(act[0]), float(act[1]), float(act[2])

            nxt, r, c, done, info = env.step(act, delta=d)

            # robust for Lbw (remaining bw)
            Lbw = float(info.get("Lbw", nxt[6]))
            B = alpha * (1.0 - Lbw)

            # ✅ Lagrangian objective + explicit over-defend penalties
            r_lag = float(r - lam * c - wB * B - wa * alpha - wt * theta - we * eta)

            obs_buf.append(obs.astype(np.float32))
            act_buf.append(act)
            logp_buf.append(float(logp.item()))
            rew_buf.append(r_lag)
            done_buf.append(1.0 if done else 0.0)
            val_buf.append(float(v.item()))

            obs = nxt
            ep_ret += float(r)     # report raw reward
            ep_cost_sum += float(c)

            global_step += 1
            if done:
                break

        mean_cost = ep_cost_sum / max(1, len(rew_buf))
        lam = dual_update_lambda(lam, lr_lambda, mean_cost, cost_limit)

        # bootstrap
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _a, _lp, v_last = ac.act(x, deterministic=True)
            v_last = float(v_last.item())

        vals = np.array(val_buf + [v_last], dtype=np.float32)
        rews = np.array(rew_buf, dtype=np.float32)
        dones = np.array(done_buf, dtype=np.float32)
        adv, ret = compute_gae(rews, vals, dones, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        act_t = torch.tensor(np.array(act_buf), dtype=torch.float32, device=device)
        logp_old = torch.tensor(np.array(logp_buf), dtype=torch.float32, device=device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
        ret_t = torch.tensor(ret, dtype=torch.float32, device=device)

        n = obs_t.shape[0]
        idx = np.arange(n)

        for _ in range(ppo_cfg.epochs):
            np.random.shuffle(idx)
            for s in range(0, n, ppo_cfg.minibatch):
                mb = idx[s : s + ppo_cfg.minibatch]
                mb_obs = obs_t[mb]
                mb_act = act_t[mb]

                logp = ac.logp_of_action(mb_obs, mb_act)
                ratio = torch.exp(logp - logp_old[mb])
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_ratio, 1.0 + ppo_cfg.clip_ratio) * adv_t[mb]
                pi_loss = -torch.min(surr1, surr2).mean()

                vpred = ac.value(mb_obs)
                vf_loss = 0.5 * (vpred - ret_t[mb]).pow(2).mean()

                dist = ac._dist(mb_obs)
                ent = dist.entropy().sum(dim=-1).mean()

                loss = pi_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), ppo_cfg.max_grad_norm)
                opt.step()

        logs["episode_return"].append(float(ep_ret))
        logs["episode_cost"].append(float(mean_cost))
        logs["lambda"].append(float(lam))
        log(f"[PPO] ep={ep:02d} ret={ep_ret:.3f} mean_cost={mean_cost:.6f} lambda={lam:.4f} steps={global_step}/{total_steps}")

    # save checkpoint
    model_path = os.path.join(cfg.paths.model_dir, "ppo.pt")
    torch.save({"ac": ac.state_dict(), "meta": {"algo": "ppo_lagrangian_penalized", "penalty": {"wB": wB, "wa": wa, "wt": wt, "we": we}}}, model_path)
    log(f"[PPO] saved model => {model_path}")

    metrics = eval_paper_metrics(env, delta_star, ac, device=device, qmax=qlat_max)
    save_json(os.path.join(out_dir, "paper_metrics.json"), metrics)
    save_json(os.path.join(out_dir, "train_logs.json"), logs)
    log(f"[PPO] Paper metrics (sim-eval): {metrics}")


if __name__ == "__main__":
    main()

