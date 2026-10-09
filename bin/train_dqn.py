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
from src.dqn_lagrangian import DqnQNet, Replay, DqnCfg, build_action_table, epsilon, dual_update_lambda

import torch
import torch.optim as optim


def build_two_stage_ddos(T: int, silent_frac: float, delta_silent: float, delta_flood: float) -> np.ndarray:
    n1 = int(max(0, min(T, round(float(silent_frac) * T))))
    out = np.empty((T,), dtype=np.float64)
    out[:n1] = float(delta_silent)
    out[n1:] = float(delta_flood)
    return out


def eval_paper_metrics(env: SliceCmdpEnv, delta_star: np.ndarray, qnet: DqnQNet, table: np.ndarray, device: str, qmax: float):
    obs = env.reset()
    I_list, Cmec_list, alpha_list, Lbw_list, Q_list = [], [], [], [], []

    with torch.no_grad():
        for k in range(len(delta_star)):
            d = float(delta_star[k])
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            q = qnet(x)
            idx = int(torch.argmax(q, dim=-1).item())
            act = table[idx]

            obs, _r, _c, done, info = env.step(act.astype(np.float32), delta=d)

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

    out_dir = ensure_dir(os.path.join(cfg.paths.artifact_dir, "dqn"))
    log(f"[DQN] artifacts => {out_dir}")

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

    silent_frac = float(raw.get("ddos", {}).get("silent_frac", 0.35))
    delta_silent = float(raw.get("ddos", {}).get("delta_silent", b.delta_min))
    delta_flood = float(raw.get("ddos", {}).get("delta_flood", b.delta_max))
    delta_star = build_two_stage_ddos(T, silent_frac, delta_silent, delta_flood)

    train = raw["rl"]["train"]
    episodes = min(int(train.get("episodes", 30)), 30)
    steps_per_episode = int(train.get("steps_per_episode", 800))
    total_steps = episodes * steps_per_episode

    device = "cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu"

    # action table from integration.controller levels (keep as your "fair" definition)
    ctrl = raw.get("integration", {}).get("controller", {})
    alpha_levels = ctrl.get("alpha_levels", [0.0, 0.33, 0.66, 1.0])
    theta_levels = ctrl.get("theta_levels", [0.0, 0.33, 0.66, 1.0])
    eta_levels = ctrl.get("eta_levels", [0.0, 0.33, 0.66, 1.0])
    table = build_action_table(alpha_levels, theta_levels, eta_levels)
    n_actions = int(table.shape[0])

    dqn_cfg = DqnCfg(
        gamma=float(train.get("gamma", 0.99)),
        lr=float(train.get("lr_critic", 3e-4)),
        batch=int(train.get("batch_size", 256)),
        replay_size=int(train.get("replay_size", 500000)),
        warmup_steps=int(train.get("warmup_steps", 5000)),
        target_every=int(train.get("target_every", 1000)),
        grad_clip=float(train.get("grad_clip", 5.0)),
        eps_decay_steps=total_steps,
        eps_start=float(train.get("eps_start", 1.0)),
        eps_end=float(train.get("eps_end", 0.05)),
    )

    # ===== New: explicit cost of over-defending (ONLY for PPO/DQN, SAC unchanged) =====
    pen = train.get("penalty", {})
    wB = float(pen.get("wB", 0.45))
    wa = float(pen.get("wa", 0.03))
    wt = float(pen.get("wt", 0.10))
    we = float(pen.get("we", 0.15))
    log(f"[DQN] penalty: wB={wB}, wa={wa}, wt={wt}, we={we}")

    q = DqnQNet(obs_dim=8, n_actions=n_actions).to(device)
    qt = DqnQNet(obs_dim=8, n_actions=n_actions).to(device)
    qt.load_state_dict(q.state_dict())

    opt = optim.Adam(q.parameters(), lr=dqn_cfg.lr)
    rb = Replay(dqn_cfg.replay_size, obs_dim=8)

    # Lagrange multiplier (fair with SAC)
    lam = 0.0
    lr_lambda = float(train.get("lr_lambda", 3e-4))
    cost_limit = float(train.get("cost_limit", 0.0))

    global_step = 0
    for ep in range(episodes):
        obs = env.reset()
        ep_ret = 0.0
        ep_cost_sum = 0.0

        for k in range(steps_per_episode):
            d = float(delta_star[k % len(delta_star)])

            eps = epsilon(dqn_cfg, global_step)
            if (global_step < dqn_cfg.warmup_steps) or (np.random.rand() < eps):
                a_idx = int(np.random.randint(0, n_actions))
            else:
                with torch.no_grad():
                    x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    a_idx = int(torch.argmax(q(x), dim=-1).item())

            act = table[a_idx].astype(np.float32)
            alpha, theta, eta = float(act[0]), float(act[1]), float(act[2])

            nxt, r, c, done, info = env.step(act, delta=d)
            Lbw = float(info.get("Lbw", nxt[6]))
            B = alpha * (1.0 - Lbw)

            # ✅ Lagrangian objective + explicit over-defend penalties
            r_lag = float(r - lam * c - wB * B - wa * alpha - wt * theta - we * eta)

            rb.add(obs, a_idx, r_lag, nxt, done)

            obs = nxt
            ep_ret += float(r)
            ep_cost_sum += float(c)

            # update
            if rb.n >= dqn_cfg.batch and global_step >= dqn_cfg.warmup_steps:
                o, a, r_b, n_b, d_b = rb.sample(dqn_cfg.batch)
                o_t = torch.tensor(o, dtype=torch.float32, device=device)
                a_t = torch.tensor(a, dtype=torch.int64, device=device)
                r_t = torch.tensor(r_b, dtype=torch.float32, device=device)
                n_t = torch.tensor(n_b, dtype=torch.float32, device=device)
                d_t = torch.tensor(d_b, dtype=torch.float32, device=device)

                qv = q(o_t).gather(1, a_t.view(-1, 1)).squeeze(1)
                with torch.no_grad():
                    nxt_q = qt(n_t).max(dim=1).values
                    target = r_t + dqn_cfg.gamma * (1.0 - d_t) * nxt_q
                loss = (qv - target).pow(2).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(), dqn_cfg.grad_clip)
                opt.step()

            if (global_step + 1) % dqn_cfg.target_every == 0:
                qt.load_state_dict(q.state_dict())

            global_step += 1
            if done:
                break

        mean_cost = ep_cost_sum / max(1, k + 1)
        lam = dual_update_lambda(lam, lr_lambda, mean_cost, cost_limit)
        log(f"[DQN] ep={ep:02d} ret={ep_ret:.3f} mean_cost={mean_cost:.6f} lambda={lam:.4f} steps={global_step}/{total_steps}")

    model_path = os.path.join(cfg.paths.model_dir, "dqn.pt")
    # NOTE: action_table remains numpy; your real_controller now supports fallback to weights_only=False.
    torch.save(
        {"q": q.state_dict(), "action_table": table, "meta": {"algo": "dqn_lagrangian_penalized", "penalty": {"wB": wB, "wa": wa, "wt": wt, "we": we}}},
        model_path,
    )
    log(f"[DQN] saved model => {model_path}")

    metrics = eval_paper_metrics(env, delta_star, q, table, device=device, qmax=qlat_max)
    save_json(os.path.join(out_dir, "paper_metrics.json"), metrics)
    log(f"[DQN] Paper metrics (sim-eval): {metrics}")


if __name__ == "__main__":
    main()

