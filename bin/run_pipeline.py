from __future__ import annotations

import os
import sys
import time
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.utils import set_seed, ensure_dir, save_json, append_csv_row, log
from src.dynamics import DynParams, Bounds
from src.costs import CostSpec
from src.game_solver import solve_game_fbe, solve_defender_br_fixed_delta
from src.env_cmdp import SliceCmdpEnv, ResourceModel
from src.sac_lagrangian import SacLagrangian, SacCfg, ReplayBuffer
from src.plotting import plot_game_solution, plot_rl_curves, plot_eval_trajectory


def build_two_stage_ddos(delta_raw: np.ndarray, *, silent_frac: float, delta_silent: float, delta_flood: float) -> np.ndarray:
    n = int(len(delta_raw))
    n1 = int(max(0, min(n, round(float(silent_frac) * n))))
    out = np.empty_like(delta_raw, dtype=np.float64)
    out[:n1] = float(delta_silent)
    out[n1:] = float(delta_flood)
    return out


def _sample_warmup_action(delta: float, b: Bounds) -> np.ndarray:
    """Mildly defense-biased warmup, so replay contains sensible traces."""
    if b.delta_max > b.delta_min:
        d_rel = (float(delta) - float(b.delta_min)) / (float(b.delta_max) - float(b.delta_min))
    else:
        d_rel = 0.0
    d_rel = float(np.clip(d_rel, 0.0, 1.0))
    alpha = np.clip(0.40 + 0.28 * d_rel + np.random.normal(0.0, 0.05), 0.0, 1.0)
    theta = np.clip(0.60 + 0.15 * d_rel + np.random.normal(0.0, 0.04), 0.0, 1.0)
    eta = np.clip(0.32 + 0.24 * d_rel + np.random.normal(0.0, 0.05), 0.0, 1.0)
    return np.array([alpha, theta, eta], dtype=np.float32)


def _rm_if_exists(p: str) -> None:
    try:
        if os.path.exists(p):
            os.remove(p)
    except Exception:
        pass


def _maybe_set_torch_threads(n_threads: int) -> None:
    try:
        import torch
        if n_threads > 0:
            torch.set_num_threads(int(n_threads))
            try:
                torch.set_num_interop_threads(int(n_threads))
            except Exception:
                pass
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SIUVR pipeline experiment.")
    parser.add_argument(
        "--config",
        default=os.path.join(PROJECT_ROOT, "conf", "experiment.yaml"),
        help="Path to the experiment yaml config file.",
    )
    parser.add_argument(
        "--no-lagrangian",
        action="store_true",
        help="Disable Lagrangian constraint multiplier (strict no-lambda ablation).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override saved model filename (default: agent.pt, or agent_no_lambda_strict.pt with --no-lagrangian).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cfg_path = os.path.abspath(args.config)
    cfg = load_config(cfg_path)
    if not os.path.isdir(cfg.paths.root):
        cfg.paths.root = PROJECT_ROOT
        cfg.paths.logs_dir = ensure_dir(os.path.join(PROJECT_ROOT, "logs"))
        cfg.paths.model_dir = ensure_dir(os.path.join(PROJECT_ROOT, "model"))
        cfg.paths.artifact_dir = ensure_dir(os.path.join(PROJECT_ROOT, "logs", "artifacts"))

    raw = cfg.raw
    set_seed(int(raw["seed"]))

    out_dir = ensure_dir(os.path.join(cfg.paths.artifact_dir, "pipeline"))
    log(f"[PIPE] config => {cfg_path}")
    log(f"[PIPE] artifacts => {out_dir}")

    sim = raw["simulation"]
    step_sec = float(sim["step_sec"])
    horizon_sec = float(sim["horizon_sec"])
    T = int(horizon_sec / step_sec)

    init = sim["init_state"]
    R0 = float(init.get("R", max(0.0, 1.0 - float(init["S"]) - float(init["I"]) - float(init["U"]) - float(init["V"]))))
    init_state = np.array([init["S"], init["I"], init["U"], init["V"], R0], dtype=np.float64)

    p0 = sim["params"]
    p = DynParams(
        beta=float(p0["beta"]),
        mu=float(p0["mu"]),
        gamma=float(p0["gamma"]),
        eta=float(p0.get("eta", 0.26)),
        phi=float(p0["phi"]),
        epsilon=float(p0["epsilon"]),
        lam=float(p0["lambda"]),
        xi=float(p0.get("xi", 0.006)),
    )

    b0 = sim["bounds"]
    b = Bounds(
        delta_min=float(b0["delta_min"]),
        delta_max=float(b0["delta_max"]),
        alpha_min=float(b0["alpha_min"]),
        alpha_max=float(b0["alpha_max"]),
    )

    ca = sim["cost"]["attacker"]
    ch = sim["cost"]["defender"]
    attacker_cost = CostSpec(kind=str(ca["type"]), kappa=float(ca["kappa"]), power=float(ca["power"]))
    defender_cost = CostSpec(kind=str(ch["type"]), kappa=float(ch["kappa"]), power=float(ch["power"]))

    solver_cfg = dict(sim["game_solver"])
    solver_cfg["dt"] = step_sec

    log(f"[PIPE] A) solve differential game, T={T} steps (horizon={horizon_sec}s, dt={step_sec}s)")
    game_trace = os.path.join(out_dir, "game_trace.csv")
    _rm_if_exists(game_trace)
    sol = solve_game_fbe(T, init_state, p, b, attacker_cost, defender_cost, solver_cfg, game_trace, dt=step_sec, verbose=True)

    ddos_cfg = raw.get("ddos", {})
    silent_frac = float(ddos_cfg.get("silent_frac", 0.35))
    delta_silent = float(ddos_cfg.get("delta_silent", 0.02))
    delta_flood = float(ddos_cfg.get("delta_flood", 0.45))
    delta_star = build_two_stage_ddos(sol.delta, silent_frac=silent_frac, delta_silent=delta_silent, delta_flood=delta_flood)

    def_br_trace = os.path.join(out_dir, "defender_br_trace.csv")
    _rm_if_exists(def_br_trace)
    traj_br, alpha_br, Jh_br, it_br = solve_defender_br_fixed_delta(
        T, init_state, delta_star, p, b, defender_cost, solver_cfg, def_br_trace, dt=step_sec, verbose=True
    )
    game_paths = plot_game_solution(out_dir, sol.t, traj_br, delta_star, alpha_br)

    log("[PIPE] B) train SAC-Lagrangian on CMDP (obs dim=8, act dim=3)")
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

    env = SliceCmdpEnv(init_state, p, b, rm, reward_cfg, qlat_max, step_sec, T)

    train = raw["rl"]["train"]
    episodes = min(int(train.get("episodes", 60)), 30)
    progress_every = max(1, int(train.get("progress_every_steps", 100)))
    _maybe_set_torch_threads(int(train.get("torch_num_threads", 1)))

    use_lagrangian = not args.no_lagrangian
    sac_cfg = SacCfg(
        gamma=float(train["gamma"]),
        tau=float(train["tau"]),
        lr_actor=float(train["lr_actor"]),
        lr_critic=float(train["lr_critic"]),
        lr_alpha=float(train["lr_alpha"]),
        lr_lambda=float(train["lr_lambda"]),
        target_entropy=float(train["target_entropy"]),
        grad_clip=float(train["grad_clip"]),
        use_lagrangian=use_lagrangian,
    )
    log(f"[PIPE] use_lagrangian={use_lagrangian}")
    device = "cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu"
    agent = SacLagrangian(obs_dim=8, act_dim=3, cfg=sac_cfg, device=device)
    buf = ReplayBuffer(obs_dim=8, act_dim=3, size=int(train["replay_size"]))

    warmup = int(train["warmup_steps"])
    batch = int(train["batch_size"])
    update_every = int(train["update_every"])
    updates_per_step = int(train["updates_per_step"])
    steps_per_episode = int(train["steps_per_episode"])
    cost_limit = 0.0
    logs = {"episode_return": [], "episode_cost": [], "lambda": []}

    rl_trace = os.path.join(out_dir, "rl_trace.csv")
    _rm_if_exists(rl_trace)
    rl_header = ["episode", "episode_return", "mean_cost", "lambda", "global_step"]
    global_step = 0

    window = int(train.get("early_stop_window", 8))
    min_eps = int(train.get("early_stop_min_episodes", 12))
    ret_tol = float(train.get("early_stop_return_tol", 8.0))
    lam_tol = float(train.get("early_stop_lambda_tol", 0.02))
    cost_margin = float(train.get("early_stop_cost_margin", 0.0))
    window_cost, window_ret, window_lam = [], [], []

    train_start = time.time()
    for ep in range(episodes):
        obs = env.reset()
        ep_ret = 0.0
        ep_cost_sum = 0.0
        ep_updates = 0
        last_update_info = None
        ep_start = time.time()
        log(f"[RL] episode {ep + 1}/{episodes} started (warmup_until_step={warmup}, current_global_step={global_step})")

        for k in range(steps_per_episode):
            d = float(delta_star[k % len(delta_star)])
            if global_step < warmup:
                act = _sample_warmup_action(d, b)
            else:
                act = agent.act(obs, deterministic=False).astype(np.float32)
            nxt, rew, cost, done, info = env.step(act, delta=d)
            buf.add(obs, act, rew, cost, nxt, float(done))
            obs = nxt
            ep_ret += rew
            ep_cost_sum += cost
            if global_step >= warmup and buf.len >= batch and global_step % update_every == 0:
                for _ in range(updates_per_step):
                    last_update_info = agent.update(buf.sample(batch), cost_limit=cost_limit)
                    ep_updates += 1
            global_step += 1
            if ((k + 1) % progress_every == 0) or (k == 0):
                elapsed = time.time() - ep_start
                phase = "warmup" if global_step < warmup else "train"
                if last_update_info is None:
                    upd_text = "updates_ep=0"
                else:
                    upd_text = (
                        f"updates_ep={ep_updates} loss_q={last_update_info['loss_q']:.4f} "
                        f"loss_actor={last_update_info['loss_actor']:.4f} alpha={last_update_info['alpha']:.4f} "
                        f"lambda={last_update_info['lambda']:.4f}"
                    )
                log(
                    f"[RL][{phase}] ep={ep + 1}/{episodes} step={k + 1}/{steps_per_episode} "
                    f"global_step={global_step} buffer={buf.len} {upd_text} "
                    f"last_rew={rew:.4f} last_cost={cost:.4f} elapsed={elapsed:.1f}s"
                )
            if done:
                break

        mean_cost = ep_cost_sum / max(1, k + 1)
        lam_val = agent.update_lambda_on_policy(mean_cost=mean_cost, cost_limit=cost_limit)
        logs["episode_return"].append(ep_ret)
        logs["episode_cost"].append(mean_cost)
        logs["lambda"].append(lam_val)
        append_csv_row(rl_trace, rl_header, [ep, ep_ret, mean_cost, lam_val, global_step])

        ep_elapsed = time.time() - ep_start
        total_elapsed = time.time() - train_start
        log(
            f"[RL] ep={ep + 1:03d}/{episodes} return={ep_ret:.4f} mean_cost={mean_cost:.6f} "
            f"lambda={lam_val:.6f} steps={k + 1} global_step={global_step} updates_ep={ep_updates} "
            f"ep_time={ep_elapsed:.1f}s total_time={total_elapsed:.1f}s"
        )

        window_cost.append(mean_cost)
        window_ret.append(ep_ret)
        window_lam.append(lam_val)
        if len(window_cost) > window:
            window_cost.pop(0)
            window_ret.pop(0)
            window_lam.pop(0)
        if ep + 1 >= min_eps and len(window_cost) == window:
            if all(c <= cost_limit + cost_margin for c in window_cost) and (max(window_ret) - min(window_ret) < ret_tol) and (max(window_lam) - min(window_lam) < lam_tol):
                log("[RL] early stop triggered")
                break

    default_name = "agent.pt" if use_lagrangian else "agent_no_lambda_strict.pt"
    model_name = args.model_name or default_name
    model_path = os.path.join(cfg.paths.model_dir, model_name)
    agent.save(model_path)
    rl_paths = plot_rl_curves(out_dir, logs)

    log("[PIPE] C) evaluate learned policy (deterministic)")
    eval_steps = T
    obs = env.reset()
    traj = np.zeros((eval_steps + 1, 5), dtype=np.float64)
    traj[0] = env.state5.copy()
    actions = np.zeros((eval_steps, 3), dtype=np.float64)
    deltas = np.zeros((eval_steps,), dtype=np.float64)
    info_series = {"Bslice": [], "Cmec": [], "Lbw": [], "Qlat": [], "constraint": [], "reward": []}

    for k in range(eval_steps):
        d = float(delta_star[k])
        act = agent.act(obs, deterministic=True).astype(np.float32)
        nxt, rew, cost, done, info = env.step(act, delta=d)
        traj[k + 1] = env.state5.copy()
        actions[k] = act
        deltas[k] = d
        for key in ("Bslice", "Cmec", "Lbw", "Qlat"):
            info_series[key].append(info[key])
        info_series["constraint"].append(cost)
        info_series["reward"].append(rew)
        obs = nxt

    for k in info_series:
        info_series[k] = np.array(info_series[k], dtype=np.float64)
    eval_paths = plot_eval_trajectory(out_dir, traj, actions, deltas, info_series)

    eval_trace_csv = os.path.join(out_dir, "eval_compartment_trace.csv")
    _rm_if_exists(eval_trace_csv)
    eval_trace_header = ["step", "t_sec", "S", "I", "U", "V", "R"]
    for k in range(eval_steps + 1):
        append_csv_row(eval_trace_csv, eval_trace_header, [k, k * step_sec, traj[k, 0], traj[k, 1], traj[k, 2], traj[k, 3], traj[k, 4]])

    eval_summary = {
        "I_peak": float(traj[:, 1].max()),
        "I_final": float(traj[-1, 1]),
        "R_final": float(traj[-1, 4]),
        "constraint_mean": float(info_series["constraint"].mean()),
        "constraint_max": float(info_series["constraint"].max()),
        "Qlat_mean": float(info_series["Qlat"].mean()),
        "Qlat_max": float(info_series["Qlat"].max()),
        "alpha_mean": float(actions[:, 0].mean()),
        "theta_mean": float(actions[:, 1].mean()),
        "eta_mean": float(actions[:, 2].mean()),
    }
    save_json(os.path.join(out_dir, "eval_summary.json"), eval_summary)
    save_json(os.path.join(out_dir, "manifest.json"), {
        "game": {"iters": sol.iters, "J_att": sol.J_att, "J_def": sol.J_def, "plots": game_paths, "trace": game_trace},
        "rl": {"model_path": model_path, "plots": rl_paths, "trace": rl_trace},
        "eval": {"plots": eval_paths, "summary": eval_summary, "trace": eval_trace_csv},
    })
    log("[PIPE] DONE")


if __name__ == "__main__":
    main()

