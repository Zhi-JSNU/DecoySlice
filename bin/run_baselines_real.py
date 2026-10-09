#!/usr/bin/env python3
# bin/run_baselines_real.py
from __future__ import annotations

import os
import sys
import time
import copy
import argparse
import inspect
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
os.environ["USE_MEASURED_METRICS"] = "0"

# ----------------- robust import path -----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.real_estimator import OnlineSIUVEstimator, SamplingCfg, TwoStageCfg
from src.utils import ensure_dir, save_json, clip

from src.real_metrics import RealProbeCfg, RealMetrics
from src.real_actuation import ActuationCfg, RealActuator
from src.real_attack import AttackCfg, AttackGenerator
from src.plotting_real import plot_real_pipeline_13, inject_plot_metrics


# =============================================================================
# Baseline controllers (DO NOT touch paper-model code)
# =============================================================================

@dataclass
class StaticRLControllerCfg:
    """Static-RL: fixed trapping ratio α, no online learning."""
    alpha: float = 0.25
    theta: float = 0.0
    eta: float = 0.0


class StaticRLController:
    def __init__(self, cfg: StaticRLControllerCfg):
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
class ThresholdLimitingCfg:
    """Threshold-Limiting: traditional threshold-based throttling (θ piecewise).
    risk proxy:
      - "I"          -> obs[1]
      - "bw"         -> obs[4] (Bslice proxy)
      - "I_plus_bw"  -> 0.6*I + 0.4*Bslice
    """
    risk: str = "I"
    th1: float = 0.08
    th2: float = 0.18
    theta_low: float = 0.0
    theta_mid: float = 0.66
    theta_high: float = 1.0
    eta: float = 0.0


class ThresholdLimitingController:
    def __init__(self, cfg: ThresholdLimitingCfg):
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
        # baseline definition: no redirect/honeynet, only throttling
        return (0.0, float(clip(theta, 0.0, 1.0)), float(clip(self.cfg.eta, 0.0, 1.0)))


@dataclass
class ElasticSliceCfg:
    """Elastic-Slice: bandwidth hotspot driven migration/offloading.
    Approximated here by: increase α when Bslice exceeds bw_hot_th.
    """
    bw_hot_th: float = 0.35
    alpha_base: float = 0.05
    alpha_gain: float = 1.4
    alpha_max: float = 1.0
    theta: float = 0.0
    eta: float = 0.0


class ElasticSliceController:
    def __init__(self, cfg: ElasticSliceCfg):
        self.cfg = cfg

    def act(self, obs: np.ndarray, t: float) -> Tuple[float, float, float]:
        _ = t
        Bslice = float(obs[4])  # Bslice proxy in [0,1]
        x = max(0.0, Bslice - float(self.cfg.bw_hot_th))
        alpha = float(self.cfg.alpha_base + self.cfg.alpha_gain * x)
        alpha = float(min(float(self.cfg.alpha_max), alpha))
        return (
            float(clip(alpha, 0.0, 1.0)),
            float(clip(self.cfg.theta, 0.0, 1.0)),
            float(clip(self.cfg.eta, 0.0, 1.0)),
        )


# =============================================================================
# Utilities
# =============================================================================

def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def dev_ipv4(dev: str) -> Optional[str]:
    """Get IPv4 address (no CIDR) of a Linux interface, e.g. ogstunb -> 10.45.0.1"""
    try:
        p = subprocess.run(
            ["bash", "-lc", f"ip -o -4 addr show dev {dev} | awk '{{print $4}}' | head -n1"],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            return None
        cidr = (p.stdout or "").strip()
        if not cidr:
            return None
        return cidr.split("/")[0]
    except Exception:
        return None


def map_metrics_to_obs(S: float, I: float, U: float, V: float, cpu: float, bw: float, sess: float) -> np.ndarray:
    """
    与论文/现有 pipeline 对齐：
      obs = [S, I, U, V, Bslice, Cmec, Lbw, Qlat]
    """
    Bslice = clip(0.4 * bw + 0.6 * sess, 0.0, 1.0)
    Cmec = clip(cpu, 0.0, 2.0)
    Lbw = clip(1.0 - bw, 0.0, 1.0)
    Qlat = clip(0.1 + 0.9 * cpu + 0.6 * bw, 0.0, 3.0)
    return np.array([S, I, U, V, Bslice, Cmec, Lbw, Qlat], dtype=np.float32)


def get_infected_ue_ips(estimator) -> List[str]:
    """OnlineSIUVEstimator.infected is a property in this project."""
    inf = getattr(estimator, "infected", None)
    if callable(inf):
        try:
            return list(inf())
        except Exception:
            return []
    if isinstance(inf, (list, tuple)):
        return list(inf)
    return []


# =============================================================================
# Evaluation (lightweight, baseline-only; no need to modify paper model)
# =============================================================================

@dataclass
class EvalCfg:
    Cmax: float = 1.0
    qlat_max: float = 1.0
    pkt_bytes: int = 1200


def eval_records(records: List[Dict[str, Any]], cfg: EvalCfg) -> Dict[str, float]:
    """Paper-style metrics:
      - A: availability (1 - violation rate)
      - avg_Cmec: mean cpu
      - max_I: peak infection
      - avg_B_honeypot: honeypot overhead (prefer redirect pkts if present)
    """
    if not records:
        return {"A": 0.0, "avg_Cmec": 0.0, "max_I": 0.0, "avg_B_honeypot": 0.0}

    cpu = np.array([float(r.get("cpu", 0.0)) for r in records], dtype=np.float64)
    I = np.array([float(r.get("I", 0.0)) for r in records], dtype=np.float64)

    obs = [r.get("obs") or [0] * 8 for r in records]
    qlat = np.array([float(o[7]) for o in obs], dtype=np.float64)

    failed = (cpu > float(cfg.Cmax)) | (qlat > float(cfg.qlat_max))
    A = 1.0 - float(np.mean(failed.astype(np.float64)))

    # honeypot overhead:
    # prefer redirect counter -> bps -> normalized by baseline bw if possible; else fallback alpha*bw
    red = np.array([float(r.get("redirect_delta", 0.0)) for r in records], dtype=np.float64)
    t = np.array([float(r.get("t", 0.0)) for r in records], dtype=np.float64)
    if len(t) >= 2:
        dt = float(np.median(np.diff(t)))
        dt = max(dt, 1e-6)
    else:
        dt = 1.0

    red_bps = float(np.mean(red) * float(cfg.pkt_bytes) / dt)

    bw_base = np.array([float(r.get("bw_baseline_Bps", 0.0)) for r in records], dtype=np.float64)
    base = float(np.mean(bw_base))
    if base > 1e-9:
        avg_B_honeypot = float(red_bps / base)
    else:
        alpha = np.array([float(r.get("alpha", 0.0)) for r in records], dtype=np.float64)
        bw = np.array([float(r.get("bw", 0.0)) for r in records], dtype=np.float64)
        avg_B_honeypot = float(np.mean(alpha * bw))

    return {
        "A": float(A),
        "avg_Cmec": float(np.mean(cpu)),
        "max_I": float(np.max(I)),
        "avg_B_honeypot": float(avg_B_honeypot),
    }


# =============================================================================
# Main runner
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="conf/experiment.yaml")
    ap.add_argument("--dry-run", action="store_true", help="不下发 tc/nft/iptables，只采集/打印/画图")
    ap.add_argument("--dump-every", type=float, default=5.0, help="每隔多少秒打印一次（0 关闭）")
    ap.add_argument("--force-src-dev", default="",
                    help="可选：强制攻击源IP使用该网卡的本机IPv4（例如 ogstunb），避免绑定UE IP失败导致bw/nat为0")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = cfg.raw
    integ = raw.get("integration", {})
    if not integ.get("enable", False):
        print("integration.enable is false (set true in conf/experiment.yaml).")
        return

    # Output root
    base_out = ensure_dir(os.path.join(cfg.paths.artifact_dir, f"baselines-real-{now_ts()}"))

    sim = raw.get("simulation", {})
    step_sec = float(sim.get("step_sec", 0.5))
    steps = int(integ.get("pipeline_steps", 800))
    seed = int(raw.get("seed", 7))

    # ---- metrics ----
    pcfg = RealProbeCfg(
        upf_metrics_url=str(integ["open5gs"]["upf_metrics_url"]),
        smf_metrics_url=str(integ["open5gs"]["smf_metrics_url"]),
        amf_metrics_url=str(integ["open5gs"]["amf_metrics_url"]),
        tun_business=str(integ["net"]["tun_business"]),
        tun_control=str(integ["net"]["tun_control"]),
        tun_honeynet=str(integ["net"]["tun_honeynet"]),
        rate_scale_Bps=float(integ.get("rate_scale_Bps", 5e6)),
        sample_dt=step_sec,
    )

    # ---- estimator config ----
    est_raw = raw.get("estimator", {})
    scfg = SamplingCfg(
        beta_choices=tuple(est_raw.get("beta_choices", [0.1, 0.2, 0.3])),
        delta_choices=tuple(est_raw.get("delta_choices", [0.1, 0.2, 0.3])),
        beta_hold_steps=int(est_raw.get("beta_hold_steps", 50)),
        delta_hold_steps=int(est_raw.get("delta_hold_steps", 10)),
    )
    tcfg = TwoStageCfg(
        stage1_steps=int(est_raw.get("stage1_steps", 200)),
        stage2_end=int(est_raw.get("stage2_end", 600)),
        beta_scale_silent=float(est_raw.get("beta_scale_silent", 0.02)),
        beta_scale_flood=float(est_raw.get("beta_scale_flood", 0.08)),
        delta_scale_silent=float(est_raw.get("delta_scale_silent", 0.01)),
        delta_scale_flood=float(est_raw.get("delta_scale_flood", 0.12)),
        beta_scale_mitigate=float(est_raw.get("beta_scale_mitigate", 0.006)),
        delta_scale_mitigate=float(est_raw.get("delta_scale_mitigate", 0.006)),
        phi_mitigate=float(est_raw.get("phi_mitigate", 0.0006)),
    )

    # ---- attacker config (copied from YAML) ----
    atk_raw = raw.get("attack", {})
    atk_cfg = AttackCfg(
        enable=bool(atk_raw.get("enable", True)),
        dst_ip=str(atk_raw.get("dst_ip", "172.19.0.2")),
        dst_port=int(atk_raw.get("dst_port", 9000)),
        src_ip=str(atk_raw.get("src_ip", "10.45.0.10")),
        ue_src_ips=list(atk_raw.get("ue_src_ips", [])),
        mode=str(atk_raw.get("mode", "two_stage")),
        stage1_steps=int(atk_raw.get("stage1_steps", 200)),
        scan_ports=list(atk_raw.get("scan_ports", [22, 23, 80, 443, 9000])),
        scan_pps=int(atk_raw.get("scan_pps", 2)),
        flood_pps_per_bot_min=int(atk_raw.get("flood_pps_per_bot_min", 5)),
        flood_pps_per_bot_max=int(atk_raw.get("flood_pps_per_bot_max", 60)),
        max_bots=int(atk_raw.get("max_bots", 30)),
        payload_prefix=str(atk_raw.get("payload_prefix", "ATTACK")),
        tick_sec=float(atk_raw.get("tick_sec", 0.2)),
        ramp_down_start_step=int(atk_raw.get("ramp_down_start_step", 600)),
        ramp_down_steps=int(atk_raw.get("ramp_down_steps", 120)),
        external_inject=bool(atk_raw.get("external_inject", True)),
    )

    # Optional: force attacker src ip
    if args.force_src_dev:
        ip = dev_ipv4(args.force_src_dev)
        if ip:
            atk_cfg.src_ip = ip
            atk_cfg.ue_src_ips = []  # avoid bind to non-local UE IPs
            print(f"[INFO] force attacker src_ip={ip} (dev={args.force_src_dev}), clear ue_src_ips")

    # ---- baseline runs definition ----
    # NOTE:
    #   - Static-RL / Elastic-Slice: enable redirect, disable tc
    #   - Threshold-Limiting: disable redirect, enable tc
    act_base = integ.get("actuation", {})

    runs = [
        (
            "static_rl",
            StaticRLController(StaticRLControllerCfg(alpha=0.25, theta=0.0, eta=0.0)),
            {"redirect_enable": True, "apply_tc": False},
        ),
        (
            "threshold_limiting",
            ThresholdLimitingController(
                ThresholdLimitingCfg(
                    risk="I",
                    th1=0.08,
                    th2=0.18,
                    theta_low=0.0,
                    theta_mid=0.66,
                    theta_high=1.0,
                    eta=0.0,
                )
            ),
            {"redirect_enable": False, "apply_tc": True},
        ),
        (
            "elastic_slice",
            ElasticSliceController(
                ElasticSliceCfg(
                    bw_hot_th=0.35,
                    alpha_base=0.05,
                    alpha_gain=1.4,
                    alpha_max=1.0,
                    theta=0.0,
                    eta=0.0,
                )
            ),
            {"redirect_enable": True, "apply_tc": False},
        ),
    ]

    summary: Dict[str, Any] = {"runs": {}}

    for name, controller, act_over in runs:
        out_dir = ensure_dir(os.path.join(base_out, name))
        print("\n==============================")
        print(f"[BASELINE] {name}")
        print(f"steps={steps}, step_sec={step_sec}, seed={seed}")
        print(f"out_dir={out_dir}")
        print("==============================\n")

        # ----- per-run instances -----
        prober = RealMetrics(pcfg)
        estimator = OnlineSIUVEstimator(scfg, tcfg, seed=seed)

        # actuation cfg = YAML actuation + override
        act = copy.deepcopy(act_base)
        act.update(act_over or {})
        acfg = ActuationCfg(
            tun_business=str(integ["net"]["tun_business"]),
            tun_control=str(integ["net"]["tun_control"]),
            tc_rate_mbps_min=int(act.get("tc_rate_mbps_min", 5)),
            tc_rate_mbps_max=int(act.get("tc_rate_mbps_max", 200)),
            apply_tc=bool(act.get("apply_tc", False)),
            redirect_enable=bool(act.get("redirect_enable", True)),
            redirect_proto=str(act.get("redirect_proto", "udp")),
            redirect_dport=int(act.get("redirect_dport", 9000)),
            honeypot_port=int(act.get("honeypot_port", 19000)),
            patch_enable=bool(act.get("patch_enable", True)),
            redirect_chain=str(act.get("redirect_chain", "PREROUTING")),
            redirect_iif=str(act.get("redirect_iif", "auto")),
            nat_backend=str(act.get("nat_backend", "nft")),
            redirect_src_cidr=str(act.get("redirect_src_cidr", "10.45.0.0/16")),
            redirect_dst_ip=act.get("redirect_dst_ip", None),
            ipt_bin=str(act.get("ipt_bin", "iptables-nft")),
        )
        actuator = RealActuator(acfg)

        attacker = AttackGenerator(copy.deepcopy(atk_cfg), seed=seed)

        records: List[Dict[str, Any]] = []
        alpha_prev = 0.0
        eta_prev = 0.0
        next_dump_t = 0.0
        last_nat_pkts = 0

        if (not args.dry_run) and getattr(attacker, "cfg", None) is not None and attacker.cfg.enable:
            attacker.start()

        try:
            for k in range(steps):
                t = k * step_sec

                # 1) sample real metrics
                m = prober.sample()
                ue_ips = list(m.get("ue_ips", []))

                # 2) redirect evidence
                ctr = actuator.dump_counters()
                nat_pkts = int(ctr.get("nat_pkts", 0))
                if k == 0:
                    last_nat_pkts = nat_pkts
                redirect_pkts_delta = max(0, nat_pkts - last_nat_pkts)
                last_nat_pkts = nat_pkts

                # 3) estimator step (same as paper real pipeline)
                est = estimator.step(
                    k=int(k),
                    ue_ips=ue_ips,
                    alpha=float(alpha_prev),
                    eta=float(eta_prev),
                    redirect_pkts_delta=int(redirect_pkts_delta),
                )
                S, I, U, V = float(est["S"]), float(est["I"]), float(est["U"]), float(est["V"])
                beta, delta, stage = float(est["beta"]), float(est["delta"]), str(est["stage"])

                # 4) obs -> baseline controller
                obs = map_metrics_to_obs(S, I, U, V, float(m["cpu"]), float(m["bw"]), float(m["sess"]))
                alpha, theta, eta = controller.act(obs, t)
                alpha = float(clip(alpha, 0.0, 1.0))
                theta = float(clip(theta, 0.0, 1.0))
                eta = float(clip(eta, 0.0, 1.0))

                # 5) apply + attacker update
                attacker.cfg.ue_src_ips = ue_ips
                if not args.dry_run:
                    attacker.set_step(k)
                    attacker.set_delta(delta)
                    attacker.update_bots(get_infected_ue_ips(estimator))
                    actuator.apply(alpha=alpha, theta=theta, eta=eta, ue_ips=ue_ips)

                rec = {
                    "k": int(k),
                    "t": float(t),
                    "state4": [S, I, U, V],
                    "obs": obs.tolist(),
                    "S": S,
                    "I": I,
                    "U": U,
                    "V": V,
                    "stage": stage,
                    "beta": beta,
                    "delta": delta,
                    "alpha": float(alpha),
                    "theta": float(theta),
                    "eta": float(eta),
                    "cpu": float(m["cpu"]),
                    "bw": float(m["bw"]),
                    "rate_Bps": float(m.get("rate_Bps", 0.0)),
                    "bw_baseline_Bps": float(m.get("bw_baseline", 0.0)),
                    "sess": float(m["sess"]),
                    "atk_pps": float(getattr(attacker, "last_pps_total", 0.0)),
                    "redirect_delta": int(redirect_pkts_delta),
                    "nat_pkts": int(nat_pkts),
                }
                records.append(rec)

                alpha_prev = float(alpha)
                eta_prev = float(eta)

                if args.dump_every > 0 and t >= next_dump_t:
                    next_dump_t = t + float(args.dump_every)
                    print(
                        f"[k={k:04d}] t={t:7.1f}s stage={stage:8s} "
                        f"S={S:.3f} I={I:.3f} U={U:.3f} V={V:.3f} "
                        f"alpha={alpha:.3f} theta={theta:.3f} eta={eta:.3f} "
                        f"cpu={float(m['cpu']):.3f} bw={float(m['bw']):.4f} "
                        f"rate={float(m.get('rate_Bps',0.0))/1e6:.3f}MB/s sess={float(m['sess']):.3f} "
                        f"atk_pps={float(getattr(attacker, 'last_pps_total', 0.0)):.1f} "
                        f"redirΔ={int(redirect_pkts_delta)}"
                    )

                time.sleep(step_sec)

        finally:
            try:
                attacker.stop()
            except Exception:
                pass

        inject_plot_metrics(records, force_proxy=True)
        save_json(os.path.join(out_dir, "pipeline_real_trace.json"), {"records": records})
        plot_real_pipeline_13(out_dir, records)

        ev = EvalCfg(
            Cmax=float(raw.get("cmdp", {}).get("constraint", {}).get("Cmax", 1.0)),
            qlat_max=float(raw.get("cmdp", {}).get("reward", {}).get("qlat_max", 1.0)),
        )
        metrics = eval_records(records, ev)
        save_json(os.path.join(out_dir, "eval_summary.json"), metrics)

        summary["runs"][name] = {"out_dir": out_dir, "metrics": metrics, "actuation_overrides": act_over}

    save_json(os.path.join(base_out, "baselines_summary.json"), summary)
    print(f"\n[DONE] baselines artifacts in: {base_out}")
    print(f"[DONE] summary: {os.path.join(base_out, 'baselines_summary.json')}\n")


if __name__ == "__main__":
    main()

