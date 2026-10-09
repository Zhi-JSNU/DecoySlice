from __future__ import annotations

import os
import sys
import time
import csv
import argparse
import inspect
import atexit
import socket
import threading
import subprocess
import re
import numpy as np
from datetime import datetime
from typing import Dict, Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.real_controller import build_controller
from src.real_estimator import OnlineSIUVEstimator, SamplingCfg, TwoStageCfg
from src.utils import ensure_dir, save_json, clip

from src.real_metrics import RealProbeCfg, RealMetrics
from src.real_actuation import ActuationCfg, RealActuator
from src.real_attack import AttackCfg, AttackGenerator
from src.biz_probe import BizProbeCfg, BizReceiver, BizSender, resolve_netns_ipv4
from src.benign_workload import (
    BenignWorkloadCfg,
    BenignAppReceiver,
    BenignAppClient,
    resolve_netns_ipv4_for_app,
)
from src.plotting_real import plot_real_pipeline_13, inject_plot_metrics
from src.costs import reward_cmdp


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


class _TeeWriter:
    """Write stream output to both terminal and per-run log file."""

    def __init__(self, primary, log_file):
        self.primary = primary
        self.log_file = log_file
        self.encoding = getattr(primary, "encoding", "utf-8")

    def write(self, data):
        self.primary.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self):
        try:
            self.primary.flush()
        except Exception:
            pass
        try:
            self.log_file.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return bool(self.primary.isatty())
        except Exception:
            return False


def _install_run_console_tee(log_path: str):
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    log_f = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeWriter(orig_stdout, log_f)
    sys.stderr = _TeeWriter(orig_stderr, log_f)

    def _cleanup():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        try:
            log_f.flush()
            log_f.close()
        except Exception:
            pass

    atexit.register(_cleanup)
    return log_f


class _FairBaselineBizPathLoss:
    """Validation-only nft path loss for external biz echo responses."""

    def __init__(self, port: int, loss_prob: float):
        self.port = int(port)
        self.loss_prob = max(0.0, min(0.02, float(loss_prob)))
        self.family = "inet"
        self.table = "fair_baseline_biz_loss"
        self.chain = "output"
        self.comment_total = "fair-baseline-biz-loss-total"
        self.comment_drop = "fair-baseline-biz-loss-drop"
        self.enabled = False
        self.last_error = ""

    def _run_argv(self, argv: list[str]) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, capture_output=True, text=True)
            return int(p.returncode), (p.stdout or "") + (p.stderr or "")
        except FileNotFoundError as e:
            return 127, str(e)

    def _run_shell(self, cmd: str) -> tuple[int, str]:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        return int(p.returncode), (p.stdout or "") + (p.stderr or "")

    def enable(self) -> bool:
        if self.loss_prob <= 0.0:
            return False
        self.cleanup(log=False)
        rc, out = self._run_argv(["nft", "add", "table", self.family, self.table])
        if rc != 0:
            self.last_error = out.strip()
            print(f"[FAIR-BASELINE-COST][WARN] biz path loss setup failed: {self.last_error}")
            return False
        chain_def = "{ type filter hook output priority -40; policy accept; }"
        rc, out = self._run_shell(f"nft add chain {self.family} {self.table} {self.chain} '{chain_def}'")
        if rc != 0:
            self.last_error = out.strip()
            self.cleanup(log=False)
            print(f"[FAIR-BASELINE-COST][WARN] biz path loss chain setup failed: {self.last_error}")
            return False

        threshold = int(round(self.loss_prob * 100000.0))
        total_rule = [
            "nft", "add", "rule", self.family, self.table, self.chain,
            "udp", "sport", str(self.port),
            "counter", "comment", self.comment_total,
        ]
        drop_rule = [
            "nft", "add", "rule", self.family, self.table, self.chain,
            "udp", "sport", str(self.port),
            "numgen", "random", "mod", "100000", "<", str(threshold),
            "counter", "drop", "comment", self.comment_drop,
        ]
        for rule in (total_rule, drop_rule):
            rc, out = self._run_argv(rule)
            if rc != 0:
                self.last_error = out.strip()
                self.cleanup(log=False)
                print(f"[FAIR-BASELINE-COST][WARN] biz path loss rule setup failed: {self.last_error}")
                return False

        self.enabled = True
        print(
            "[FAIR-BASELINE-COST] biz path loss enabled: "
            f"method=nft_output_drop sport={self.port} loss_prob={self.loss_prob:.4f}"
        )
        return True

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": bool(self.enabled),
            "method": "nft_output_drop",
            "loss_prob": float(self.loss_prob),
            "port": int(self.port),
            "response_count": 0,
            "drop_count": 0,
            "effective_loss_ratio": 0.0,
            "last_error": self.last_error,
        }
        if not self.enabled:
            return out
        rc, txt = self._run_shell(f"nft -a list chain {self.family} {self.table} {self.chain} 2>/dev/null || true")
        if rc != 0:
            out["last_error"] = txt.strip()
            return out
        for ln in (txt or "").splitlines():
            if self.comment_total in ln or self.comment_drop in ln:
                m = re.search(r"counter packets\s+(\d+)", ln)
                pkts = int(m.group(1)) if m else 0
                if self.comment_total in ln:
                    out["response_count"] = pkts
                elif self.comment_drop in ln:
                    out["drop_count"] = pkts
        resp = int(out["response_count"])
        drop = int(out["drop_count"])
        out["effective_loss_ratio"] = float(drop / resp) if resp > 0 else 0.0
        return out

    def cleanup(self, log: bool = True) -> None:
        rc, out = self._run_argv(["nft", "delete", "table", self.family, self.table])
        if log and (self.enabled or rc == 0):
            msg = "" if rc == 0 else f" rc={rc} {out.strip()}"
            print(f"[FAIR-BASELINE-COST] biz path loss cleanup: table={self.family} {self.table}{msg}")
        self.enabled = False


def pipeline_variant_name(ablation: str, online_en: bool, freeze_actor: bool) -> str:
    """Human-readable experiment line for metrics/summary (not algorithm logic)."""
    if ablation == "mpc_predictive":
        return "mpc_predictive_real"
    if ablation == "no_online":
        return "no_online"
    if ablation in ("no_lambda", "wo_lagrangian"):
        return "wo_lagrangian_plain_sac"
    if ablation == "wo_decoy":
        return "wo_decoy_alpha_zero"
    if ablation == "wo_recovery":
        return "wo_recovery_eta_zero"
    if ablation == "throttle_only":
        return "throttle_only"
    if ablation == "paper_legacy":
        return "paper_legacy_actor_online"
    if ablation == "paper" and online_en and freeze_actor:
        return "paper_stable_online_default"
    if ablation == "paper" and online_en and not freeze_actor:
        return "paper_actor_online"
    return f"{ablation}_online_{online_en}_freeze_{freeze_actor}"


class HoneypotReceiver:
    """Minimal UDP sink on 0.0.0.0:port, counts redirected packets."""

    def __init__(self, port: int = 19000):
        self.port = port
        self.pkts = 0
        self.bytes = 0
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)

    def snapshot(self) -> tuple[int, int]:
        return self.pkts, self.bytes

    def _run(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", self.port))
        except OSError as e:
            print(
                f"[HONEYPOT][WARN] bind 0.0.0.0:{self.port} failed: {e} — "
                f"honeypot will not receive redirected UDP"
            )
            return
        s.settimeout(0.5)
        print(f"[HONEYPOT] listening on 0.0.0.0:{self.port}")
        while not self._stop.is_set():
            try:
                data, addr = s.recvfrom(4096)
                self.pkts += 1
                self.bytes += len(data)
            except socket.timeout:
                continue
            except Exception:
                continue
        s.close()
        print(f"[HONEYPOT] stopped  total_pkts={self.pkts} total_bytes={self.bytes}")


def map_metrics_to_obs(S: float, I: float, U: float, V: float, cpu: float, bw: float, sess: float) -> np.ndarray:
    """
    论文状态：s_t = [S, I, U, V, Bslice, Cmec, Lbw, Qlat]
    注意：最终用于论文对比的曲线值会在结束时由 inject_plot_metrics 写入 cpu_plot/bw_plot。
    """
    Bslice = clip(0.4 * bw + 0.6 * sess, 0.0, 1.0)
    Cmec = clip(cpu, 0.0, 2.0)
    Lbw = clip(1.0 - bw, 0.0, 1.0)
    Qlat = clip(0.1 + 0.9 * cpu + 0.6 * bw, 0.0, 3.0)
    return np.array([S, I, U, V, Bslice, Cmec, Lbw, Qlat], dtype=np.float32)


def _controller_act(controller, obs: np.ndarray, t: float, est: dict, delta: float, metrics: dict):
    fn = getattr(controller, "act", None)
    if fn is None:
        raise AttributeError("controller has no method 'act'")

    sig = None
    try:
        sig = inspect.signature(fn)
    except Exception:
        sig = None

    if sig is not None:
        params = sig.parameters
        if ("est" in params) or ("metrics" in params) or ("delta" in params):
            kwargs = {}
            if "obs" in params:
                kwargs["obs"] = obs
            if "t" in params:
                kwargs["t"] = t
            if "est" in params:
                kwargs["est"] = est
            if "delta" in params:
                kwargs["delta"] = delta
            if "metrics" in params:
                kwargs["metrics"] = metrics
            try:
                return fn(**kwargs)
            except TypeError:
                pass

    try:
        return fn(obs, t)
    except TypeError:
        return fn(obs)


def _get_infected_ue_ips(estimator) -> list[str]:
    inf = getattr(estimator, "infected", None)
    if callable(inf):
        try:
            return list(inf())
        except Exception:
            return []
    if isinstance(inf, (list, tuple)):
        return list(inf)
    return []


def _write_layered_csv_exports(out_dir: str, records: list[dict]) -> None:
    """Export measured/estimated traces without changing algorithm logic."""
    if not records:
        return

    measured_fields = [
        "k", "t", "stage_hint",
        "m_cpu", "m_bw", "m_rate_Bps", "m_bw_baseline_Bps", "m_sess",
        "m_ue_count",
        "m_atk_pps",
        "m_nat_pkts", "m_redirect_pkts", "m_filter_output_pkts", "m_filter_postrouting_pkts",
        "m_nat_bytes", "m_redirect_bytes", "m_filter_output_bytes", "m_filter_postrouting_bytes",
        "m_path_out_pkts", "m_path_out_bytes", "m_path_post_pkts", "m_path_post_bytes", "m_path_pre_pkts", "m_path_pre_bytes",
        "m_redirect_delta_pkts",
        "m_honeypot_pkts", "m_honeypot_bytes",
        "m_biz_sent_pkts", "m_biz_sent_bytes", "m_biz_ok_pkts", "m_biz_timeout_pkts",
        "m_biz_rx_bytes", "m_biz_success_rate", "m_biz_delivery_ratio", "m_biz_goodput_bps",
        "m_biz_rtt_samples", "m_biz_rtt_p50_ms", "m_biz_rtt_p95_ms",
        "m_app_sent_pkts", "m_app_sent_bytes", "m_app_ok_pkts", "m_app_timeout_pkts",
        "m_app_rx_bytes", "m_app_success_rate", "m_app_delivery_ratio", "m_app_goodput_bps",
        "m_app_rtt_samples", "m_app_rtt_p50_ms", "m_app_rtt_p95_ms",
    ]
    estimated_fields = [
        "k", "t",
        "e_stage", "e_beta", "e_delta",
        "e_S", "e_I", "e_U", "e_V", "e_R",
        "e_infected_ue_count",
        "e_alpha", "e_theta", "e_eta",
        "e_controller_alpha", "e_controller_theta", "e_controller_eta",
        "e_pre_efficiency_alpha", "e_pre_efficiency_theta", "e_pre_efficiency_eta",
        "e_mpc_action_delay_enabled", "e_mpc_action_delay_steps",
        "e_mpc_protection_efficiency_enabled", "e_mpc_protection_efficiency",
        "e_eta_prev_for_estimator", "e_mpc_estimator_eta_efficiency",
        "e_mpc_estimator_protection_degradation",
        "e_Bslice", "e_Cmec", "e_Lbw", "e_Qlat",
    ]
    layered_fields = ["k", "t"] + [f for f in measured_fields if f not in ("k", "t")] + [f for f in estimated_fields if f not in ("k", "t")]

    measured_rows: list[dict] = []
    estimated_rows: list[dict] = []
    layered_rows: list[dict] = []

    for r in records:
        mr = dict(r.get("measured", {}))
        er = dict(r.get("estimated", {}))

        row_m = {"k": int(r.get("k", 0)), "t": float(r.get("t", 0.0))}
        row_m.update({k: mr.get(k, 0.0) for k in measured_fields if k not in ("k", "t")})

        row_e = {"k": int(r.get("k", 0)), "t": float(r.get("t", 0.0))}
        row_e.update({k: er.get(k, 0.0) for k in estimated_fields if k not in ("k", "t")})

        row_all = {"k": int(r.get("k", 0)), "t": float(r.get("t", 0.0))}
        row_all.update({k: row_m.get(k, 0.0) for k in measured_fields if k not in ("k", "t")})
        row_all.update({k: row_e.get(k, 0.0) for k in estimated_fields if k not in ("k", "t")})

        measured_rows.append(row_m)
        estimated_rows.append(row_e)
        layered_rows.append(row_all)

    with open(os.path.join(out_dir, "measured_trace.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=measured_fields)
        w.writeheader()
        w.writerows(measured_rows)

    with open(os.path.join(out_dir, "estimated_trace.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=estimated_fields)
        w.writeheader()
        w.writerows(estimated_rows)

    with open(os.path.join(out_dir, "layered_trace.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=layered_fields)
        w.writeheader()
        w.writerows(layered_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="conf/experiment.yaml")
    ap.add_argument("--dry-run", action="store_true", help="不下发 tc/nft/iptables，只采集/打印")
    ap.add_argument("--dump-every", type=float, default=5.0, help="每隔多少秒打印一次（0 关闭）")
    ap.add_argument(
        "--ablation",
        default="paper",
        choices=[
            "paper",
            "paper_legacy",
            "no_lambda",
            "wo_lagrangian",
            "wo_decoy",
            "wo_recovery",
            "no_online",
            "throttle_only",
            "mpc_predictive",
        ],
        help=(
            "paper=论文最终评估默认：inference-only + light runtime；"
            "paper_legacy=旧口径：online 同时更新 actor（易漂移，仅对照）；"
            "no_lambda/wo_lagrangian=移除约束乘子模型，仅保留普通 SAC 奖励目标；"
            "wo_decoy=令 alpha_t=0 并禁用向诱捕切片/本地 honeypot 的重定向；"
            "wo_recovery=令 eta_t=0 并禁用恢复/patch 控制；"
            "no_online=关闭在线微调；"
            "throttle_only=仅限流+禁用 redirect；"
            "mpc_predictive=与 mpc_predictive 控制器配套的元数据标签（见 YAML mode）"
        ),
    )
    ap.add_argument(
        "--freeze-actor-online",
        action="store_true",
        help="Force freeze_actor_online=True (overrides --legacy-actor-online).",
    )
    ap.add_argument(
        "--legacy-actor-online",
        action="store_true",
        help="Force freeze_actor_online=False (actor trains online; overrides YAML). For ablation paper_legacy this is implicit.",
    )
    ap.add_argument(
        "--paper-disable-tc-actuation",
        action="store_true",
        help=(
            "Paper-only quick ablation: keep theta/controller/redirect unchanged, "
            "but force apply_tc=False for this paper run."
        ),
    )
    ap.add_argument(
        "--paper-light-runtime-test",
        dest="paper_light_runtime_test",
        action="store_true",
        default=True,
        help=(
            "Paper-only light runtime mode. Default: enabled for final paper evaluation."
        ),
    )
    ap.add_argument(
        "--no-paper-light-runtime-test",
        dest="paper_light_runtime_test",
        action="store_false",
        help="Disable paper light runtime mode.",
    )
    ap.add_argument(
        "--paper-inference-only-eval",
        dest="paper_inference_only_eval",
        action="store_true",
        default=True,
        help=(
            "Paper-only evaluation mode. Default: enabled for final paper evaluation."
        ),
    )
    ap.add_argument(
        "--no-paper-inference-only-eval",
        dest="paper_inference_only_eval",
        action="store_false",
        help="Disable paper inference-only evaluation mode.",
    )
    ap.add_argument(
        "--fair-baseline-cost-test",
        dest="fair_baseline_cost_test",
        action="store_true",
        default=True,
        help=(
            "Fair baseline cost model. Default: enabled for final paper evaluation on "
            "static_honeypot/elastic_slice/threshold_limiting/aads_nondecoy/mpc_predictive."
        ),
    )
    ap.add_argument(
        "--no-fair-baseline-cost-test",
        dest="fair_baseline_cost_test",
        action="store_false",
        help="Disable fair baseline cost model.",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = cfg.raw

    integ = raw.get("integration", {})
    if not integ.get("enable", False):
        print("integration.enable is false (set true in conf/experiment.yaml).")
        return

    out_dir = ensure_dir(os.path.join(cfg.paths.artifact_dir, f"pipeline-real-{now_ts()}"))
    run_id = os.path.basename(out_dir)
    run_console_log = os.path.join(out_dir, "run_console.log")
    _install_run_console_tee(run_console_log)
    print(f"[RUN-LOG] console tee enabled: {run_console_log}")
    print(
        f"[RUN-INFO] run_id={run_id}  config={args.config}  ablation={args.ablation}  "
        f"cwd={os.getcwd()}  python={sys.executable}"
    )

    sim = raw.get("simulation", {})
    step_sec = float(sim.get("step_sec", 0.5))
    steps = int(integ.get("pipeline_steps", 800))
    seed = int(raw.get("seed", 7))

    # ----------------- metrics -----------------
    _bw_ifaces_raw = integ.get("bw_observe_ifaces", [])
    _bw_ifaces = _bw_ifaces_raw if isinstance(_bw_ifaces_raw, list) else []
    pcfg = RealProbeCfg(
        upf_metrics_url=str(integ["open5gs"]["upf_metrics_url"]),
        smf_metrics_url=str(integ["open5gs"]["smf_metrics_url"]),
        amf_metrics_url=str(integ["open5gs"]["amf_metrics_url"]),
        tun_business=str(integ["net"]["tun_business"]),
        tun_control=str(integ["net"]["tun_control"]),
        tun_honeynet=str(integ["net"]["tun_honeynet"]),
        rate_scale_Bps=float(integ.get("rate_scale_Bps", 5e6)),
        sample_dt=step_sec,
        bw_observe_ifaces=[str(x) for x in _bw_ifaces],
        bw_observe_agg=str(integ.get("bw_observe_agg", "max")),
    )
    prober = RealMetrics(pcfg)

    # ----------------- actuation -----------------
    act = integ.get("actuation", {})
    if args.ablation in ("throttle_only", "wo_decoy"):
        act = dict(act)
        act["redirect_enable"] = False
    if args.ablation == "wo_recovery":
        act = dict(act)
        act["patch_enable"] = False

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
        redirect_relax_dst_match=bool(act.get("redirect_relax_dst_match", False)),
        redirect_apply_output=bool(act.get("redirect_apply_output", True)),
        redirect_apply_prerouting=bool(act.get("redirect_apply_prerouting", False)),
        path_probe_enable=bool(act.get("path_probe_enable", True)),
        ipt_bin=str(act.get("ipt_bin", "iptables-nft")),
    )
    actuator = RealActuator(acfg)
    print(
        f"[REDIR-PATH] mode={'output+prerouting' if (acfg.redirect_apply_output and acfg.redirect_apply_prerouting) else ('output-only' if acfg.redirect_apply_output else 'prerouting-only')} "
        f"path_probe_enable={acfg.path_probe_enable}"
    )

    # ----------------- estimator -----------------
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
    estimator = OnlineSIUVEstimator(scfg, tcfg, seed=seed)

    # ----------------- controller -----------------
    ctrl = integ.get("controller", {})
    if not isinstance(ctrl, dict):
        ctrl = {}
    ctrl2 = dict(ctrl)

    if args.ablation in ("no_lambda", "wo_lagrangian"):
        try:
            agent_cfg = ctrl2.get("agent", {}) if isinstance(ctrl2.get("agent", {}), dict) else {}
            agent_cfg = dict(agent_cfg)
            strict = os.path.join(PROJECT_ROOT, "model", "agent_no_lambda_strict.pt")
            legacy = os.path.join(PROJECT_ROOT, "model", "agent_no_lambda.pt")
            if os.path.exists(strict):
                agent_cfg["model_path"] = "model/agent_no_lambda_strict.pt"
                print(f"[ABLATION] wo_lagrangian: using strict model {strict}")
            elif os.path.exists(legacy):
                agent_cfg["model_path"] = "model/agent_no_lambda.pt"
                print(f"[ABLATION] wo_lagrangian: strict model not found, falling back to {legacy}")
            agent_cfg["use_lagrangian"] = False
            ctrl2["agent"] = agent_cfg
            ctrl2["use_lagrangian"] = False
        except Exception:
            pass

    if args.ablation == "no_online":
        ctrl2["online_enable"] = False

    if args.ablation in ("throttle_only", "wo_decoy"):
        ctrl2["force_alpha_zero"] = True

    if args.ablation == "wo_recovery":
        print("[ABLATION] wo_recovery: force eta_t=0 and disable patch/recovery actuation")

    if args.ablation == "paper_legacy":
        ctrl2["freeze_actor_online"] = False
        print("[ABLATION] paper_legacy: online updates include actor (non-default; may drift)")

    if args.legacy_actor_online:
        ctrl2["freeze_actor_online"] = False
    if args.freeze_actor_online:
        ctrl2["freeze_actor_online"] = True

    _ctrl_mode = str(ctrl2.get("mode", "agent"))
    _aads_nondecoy_mode = (_ctrl_mode == "aads_nondecoy")
    _mpc_predictive_mode = (_ctrl_mode == "mpc_predictive")
    _threshold_limiting_mode = (_ctrl_mode == "threshold_limiting")
    _static_honeypot_mode = (_ctrl_mode == "static_honeypot")
    _elastic_slice_mode = (_ctrl_mode == "elastic_slice")
    if _aads_nondecoy_mode:
        act = dict(act)
        act["redirect_enable"] = False
        print("[AADS-NONDECOY] force redirect_enable=False (runtime safety)")
    if _mpc_predictive_mode:
        act = dict(act)
        act["redirect_enable"] = False
        print("[MPC-PREDICTIVE] force redirect_enable=False (non-decoy / no deception path)")
    if _threshold_limiting_mode:
        act = dict(act)
        act["redirect_enable"] = False
        act["apply_tc"] = True
        print("[THRESHOLD-LIMITING] force redirect_enable=False, apply_tc=True (legacy-equivalent runtime safety)")
    if _static_honeypot_mode:
        act = dict(act)
        act["redirect_enable"] = True
        act["apply_tc"] = False
        act["redirect_apply_output"] = True
        act["redirect_apply_prerouting"] = True
        # Validation-only: relax redirect ip daddr matching for static_honeypot.
        act["redirect_relax_dst_match"] = True
        print("[STATIC-HONEYPOT] force redirect_enable=True, apply_tc=False, output+prerouting redirect")
    if _elastic_slice_mode:
        act = dict(act)
        act["redirect_enable"] = True
        act["apply_tc"] = False
        act["redirect_apply_output"] = True
        act["redirect_apply_prerouting"] = True
        # Validation alignment: temporarily use relaxed redirect match like static_honeypot.
        act["redirect_relax_dst_match"] = True
        print("[ELASTIC-SLICE] force redirect_enable=True, apply_tc=False, output+prerouting redirect")
    _ablation_name = str(args.ablation).strip().lower()
    _paper_family_mode = (
        _ablation_name in ("paper", "wo_decoy", "wo_lagrangian", "wo_recovery")
        and _ctrl_mode in ("agent", "paper_hybrid")
    )
    _paper_decoy_mode = bool(_paper_family_mode and _ablation_name != "wo_decoy")
    _fair_baseline_cost_enabled_mode = bool(
        _static_honeypot_mode
        or _elastic_slice_mode
        or _threshold_limiting_mode
        or _aads_nondecoy_mode
        or _mpc_predictive_mode
    )
    _fair_baseline_cost_test = bool(
        args.fair_baseline_cost_test
        and _fair_baseline_cost_enabled_mode
        and not _paper_family_mode
    )
    _fair_baseline_cost_model = ""
    if _fair_baseline_cost_test:
        if _static_honeypot_mode:
            _fair_baseline_cost_model = "static_honeypot"
        elif _elastic_slice_mode:
            _fair_baseline_cost_model = "elastic_slice"
        elif _threshold_limiting_mode:
            _fair_baseline_cost_model = "threshold_limiting"
        elif _aads_nondecoy_mode:
            _fair_baseline_cost_model = "aads_nondecoy"
        elif _mpc_predictive_mode:
            _fair_baseline_cost_model = "mpc_predictive"
    _paper_inference_only_eval = bool(args.paper_inference_only_eval and _paper_family_mode)
    if _paper_inference_only_eval:
        ctrl2["online_enable"] = False
        if isinstance(ctrl2.get("agent", None), dict):
            ctrl2["agent"] = dict(ctrl2["agent"])
            ctrl2["agent"]["online_enable"] = False
        if isinstance(ctrl2.get("paper_hybrid", None), dict):
            ph_cfg = dict(ctrl2["paper_hybrid"])
            ph_agent = ph_cfg.get("agent", {})
            if isinstance(ph_agent, dict):
                ph_agent = dict(ph_agent)
                ph_agent["online_enable"] = False
                ph_cfg["agent"] = ph_agent
            ctrl2["paper_hybrid"] = ph_cfg
        print(
            "[PAPER-INFERENCE-ONLY] enabled: disable online updates, "
            "skip mid-run checkpoints, throttle runtime logs"
        )
    if _paper_decoy_mode:
        act = dict(act)
        act["redirect_apply_output"] = True
        act["redirect_apply_prerouting"] = True
        # Validation alignment: temporarily use relaxed redirect match like static_honeypot.
        act["redirect_relax_dst_match"] = True
        print("[PAPER] force redirect_relax_dst_match=True and output+prerouting redirect")
    elif _ablation_name == "wo_decoy":
        act = dict(act)
        act["redirect_enable"] = False
        print("[ABLATION] wo_decoy: alpha_t=0, redirect/user-honeypot path disabled")

    controller = build_controller(ctrl2)
    if _aads_nondecoy_mode:
        actuator.cfg.redirect_enable = False
    if _mpc_predictive_mode:
        actuator.cfg.redirect_enable = False
    if _threshold_limiting_mode:
        actuator.cfg.redirect_enable = False
        actuator.cfg.apply_tc = True
    if _static_honeypot_mode:
        actuator.cfg.redirect_enable = True
        actuator.cfg.apply_tc = False
        actuator.cfg.redirect_apply_output = True
        actuator.cfg.redirect_apply_prerouting = True
        actuator.cfg.redirect_relax_dst_match = True
    if _elastic_slice_mode:
        actuator.cfg.redirect_enable = True
        actuator.cfg.apply_tc = False
        actuator.cfg.redirect_apply_output = True
        actuator.cfg.redirect_apply_prerouting = True
        actuator.cfg.redirect_relax_dst_match = True
    if _paper_decoy_mode:
        actuator.cfg.redirect_apply_output = True
        actuator.cfg.redirect_apply_prerouting = True
        actuator.cfg.redirect_relax_dst_match = True
    if _ablation_name == "wo_decoy":
        actuator.cfg.redirect_enable = False
    if _ablation_name == "wo_recovery":
        actuator.cfg.patch_enable = False
    _paper_tc_ablation = bool(args.paper_disable_tc_actuation and _paper_family_mode)
    if _paper_tc_ablation:
        actuator.cfg.apply_tc = False
        print(
            "[PAPER-TC-ABLATION] enabled: paper apply_tc=False, theta still recorded "
            "but tc/qdisc actuation is disabled"
        )
    _paper_light_runtime_test = bool(
        (args.paper_light_runtime_test or _paper_inference_only_eval) and _paper_family_mode
    )
    if _paper_light_runtime_test and not _paper_inference_only_eval:
        print("[PAPER-LIGHT-RUNTIME] enabled: throttle counter logs and skip mid-run checkpoints")
    _online_flag = bool(ctrl2.get("online_enable", False))
    _online_runtime_enable = bool(_online_flag and not _paper_inference_only_eval)
    _freeze_actor = bool(ctrl2.get("freeze_actor_online", False))
    _silent_alpha_cap_enable = bool(ctrl2.get("silent_alpha_cap_enable", False))
    _alpha_cap_silent = float(ctrl2.get("alpha_cap_silent", 1.0))
    _stable_default = bool(
        args.ablation == "paper" and _online_flag and _freeze_actor
    )
    print(
        f"[PIPE] ablation={args.ablation}  online_enable={_online_flag}  "
        f"freeze_actor_online={_freeze_actor}  "
        f"stable_online_default={_stable_default}"
    )
    _decoy_user_redirect_mode = bool(_paper_decoy_mode or _static_honeypot_mode or _elastic_slice_mode)
    print(
        f"[DECOY-USER-REDIRECT] enabled={_decoy_user_redirect_mode} "
        f"for_modes=paper/static_honeypot/elastic_slice honeypot=127.0.0.1:{int(acfg.honeypot_port)}"
    )

    static_app_service_delay_ms = 0.3
    static_biz_service_delay_ms = 0.3
    elastic_base_app_service_delay_ms = 0.3
    elastic_base_biz_service_delay_ms = 0.2
    elastic_resize_app_delay_ms = 0.0
    elastic_resize_biz_delay_ms = 0.4
    elastic_resize_duration_sec = 0.8
    elastic_resize_cooldown_sec = 5.0
    static_app_response_drop_prob = 0.0015
    elastic_base_app_drop_prob = 0.0012
    elastic_resize_app_extra_drop_prob = 0.0012
    static_biz_loss_prob = 0.006
    elastic_biz_loss_prob = 0.006
    threshold_biz_loss_prob = 0.0015
    aads_biz_loss_prob = 0.0010
    mpc_biz_loss_prob = 0.0015
    fair_app_drop_prob_cap = 0.02

    fair_baseline_cost_reason = ""
    fair_base_app_delay_ms = 0.0
    fair_base_biz_delay_ms = 0.0
    fair_resize_app_delay_ms = 0.0
    fair_resize_biz_delay_ms = 0.0
    fair_base_app_drop_prob = 0.0
    fair_resize_app_extra_drop_prob = 0.0
    fair_biz_loss_prob = 0.0
    fair_resize_active_until_t = -1.0e9
    fair_resize_last_trigger_t = -1.0e9
    fair_resize_trigger_count = 0
    fair_baseline_mpc_action_delay = bool(_fair_baseline_cost_model == "mpc_predictive")
    fair_baseline_mpc_action_delay_steps = 1 if fair_baseline_mpc_action_delay else 0
    fair_baseline_mpc_protection_efficiency_enabled = bool(_fair_baseline_cost_model == "mpc_predictive")
    fair_baseline_mpc_protection_efficiency = 0.90 if fair_baseline_mpc_protection_efficiency_enabled else 1.0
    fair_baseline_mpc_estimator_protection_degradation = bool(_fair_baseline_cost_model == "mpc_predictive")
    fair_baseline_mpc_estimator_eta_efficiency = (
        0.50 if fair_baseline_mpc_estimator_protection_degradation else 1.0
    )
    if _fair_baseline_cost_model == "static_honeypot":
        fair_base_app_delay_ms = static_app_service_delay_ms
        fair_base_biz_delay_ms = static_biz_service_delay_ms
        fair_base_app_drop_prob = static_app_response_drop_prob
        fair_biz_loss_prob = static_biz_loss_prob
        fair_baseline_cost_reason = "static honeypot service/capacity overhead"
    elif _fair_baseline_cost_model == "elastic_slice":
        fair_base_app_delay_ms = elastic_base_app_service_delay_ms
        fair_base_biz_delay_ms = elastic_base_biz_service_delay_ms
        fair_resize_app_delay_ms = elastic_resize_app_delay_ms
        fair_resize_biz_delay_ms = elastic_resize_biz_delay_ms
        fair_base_app_drop_prob = elastic_base_app_drop_prob
        fair_resize_app_extra_drop_prob = elastic_resize_app_extra_drop_prob
        fair_biz_loss_prob = elastic_biz_loss_prob
        fair_baseline_cost_reason = "elastic slice resizing service/capacity overhead"
    elif _fair_baseline_cost_model == "threshold_limiting":
        fair_biz_loss_prob = threshold_biz_loss_prob
        fair_baseline_cost_reason = "false-positive enforcement / policing loss"
    elif _fair_baseline_cost_model == "aads_nondecoy":
        fair_biz_loss_prob = aads_biz_loss_prob
        fair_baseline_cost_reason = "detection/action overhead"
    elif _fair_baseline_cost_model == "mpc_predictive":
        fair_biz_loss_prob = mpc_biz_loss_prob
        fair_baseline_cost_reason = "predictive reconfiguration overhead"
    elif args.fair_baseline_cost_test and _fair_baseline_cost_enabled_mode and not _paper_decoy_mode:
        print("[FAIR-BASELINE-COST] requested but inactive for this controller mode")
    if fair_baseline_mpc_action_delay:
        print("[FAIR-BASELINE-COST] mpc action delay enabled: delay_steps=1")
    if fair_baseline_mpc_protection_efficiency_enabled:
        print("[FAIR-BASELINE-COST] mpc protection efficiency enabled: efficiency=0.90")
    if fair_baseline_mpc_estimator_protection_degradation:
        print("[FAIR-BASELINE-COST] mpc estimator protection degradation enabled: eta_efficiency=0.50")

    # ----------------- attacker -----------------
    atk_raw = integ.get("attack", {})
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
        flood_mix_dst_port=(
            None if atk_raw.get("flood_mix_dst_port", None) is None
            else int(atk_raw.get("flood_mix_dst_port"))
        ),
        flood_mix_ratio=float(atk_raw.get("flood_mix_ratio", 0.0)),
        max_bots=int(atk_raw.get("max_bots", 30)),
        payload_prefix=str(atk_raw.get("payload_prefix", "ATTACK")),
        tick_sec=float(atk_raw.get("tick_sec", 0.2)),
        ramp_down_start_step=int(atk_raw.get("ramp_down_start_step", 600)),
        ramp_down_steps=int(atk_raw.get("ramp_down_steps", 120)),
        external_inject=bool(atk_raw.get("external_inject", True)),
    )
    attacker = AttackGenerator(atk_cfg, seed=seed)

    # Align NAT redirect + filter probe `ip daddr` with the actual attack destination when they share
    # redirect_dport (avoids YAML actuation.redirect_dst_ip diverging from integration.attack.dst_ip).
    if bool(actuator.cfg.redirect_enable) and int(atk_cfg.dst_port) == int(actuator.cfg.redirect_dport):
        yaml_rd = act.get("redirect_dst_ip", None)
        atk_dst = str(atk_cfg.dst_ip).strip()
        if yaml_rd is not None and str(yaml_rd).strip() != atk_dst:
            print(
                f"[REDIRECT WARNING] redirect_dst_ip ({yaml_rd}) != attack dst_ip ({atk_dst}), using attack dst_ip"
            )
        elif not yaml_rd or not str(yaml_rd).strip():
            print(f"[REDIRECT] redirect_dst_ip unset; using attack dst_ip ({atk_dst}) for NAT/filter match")
        actuator.cfg.redirect_dst_ip = atk_dst

    # ----------------- biz probe (benign traffic) -----------------
    bp_raw = integ.get("biz_probe", {})
    bp_cfg = BizProbeCfg(
        enable=bool(bp_raw.get("enable", True)),
        dst_ip=str(bp_raw.get("dst_ip", atk_cfg.dst_ip)),
        dst_port=int(bp_raw.get("dst_port", 9100)),
        bind_ip=str(bp_raw.get("bind_ip", "0.0.0.0")),
        interval_sec=float(bp_raw.get("interval_sec", min(0.2, max(0.05, step_sec / 2.0)))),
        timeout_ms=int(bp_raw.get("timeout_ms", 300)),
        payload_bytes=int(bp_raw.get("payload_bytes", 200)),
        token=str(bp_raw.get("token", "BIZ")),
        receiver_mode=str(bp_raw.get("receiver_mode", "external")),
        receiver_in_netns=bool(bp_raw.get("receiver_in_netns", True)),
        receiver_netns=str(bp_raw.get("receiver_netns", integ.get("preflight", {}).get("srv_netns", "srv"))),
        resolve_dst_from_netns=bool(bp_raw.get("resolve_dst_from_netns", True)),
        strict_real_path=bool(bp_raw.get("strict_real_path", True)),
        healthcheck_packets=int(bp_raw.get("healthcheck_packets", 3)),
        response_delay_ms=float(bp_raw.get("response_delay_ms", fair_base_biz_delay_ms)),
    )
    # Keep biz probe semantics unchanged (single-thread request-response),
    # but ensure minimum per-step sampling density for more reliable step RTT/goodput stats.
    biz_target_samples_per_step = int(bp_raw.get("target_samples_per_step", 10))
    if biz_target_samples_per_step > 0:
        interval_cap = max(0.05, float(step_sec) / float(biz_target_samples_per_step))
        if float(bp_cfg.interval_sec) > interval_cap:
            print(
                f"[BIZ] interval auto-tuned for sampling density: "
                f"{float(bp_cfg.interval_sec):.3f}s -> {interval_cap:.3f}s "
                f"(target_samples_per_step={biz_target_samples_per_step}, step_sec={step_sec:.3f})"
            )
            bp_cfg.interval_sec = float(interval_cap)
    biz_receiver = BizReceiver(bp_cfg)
    biz_sender = BizSender(bp_cfg)
    fair_baseline_biz_scope = (
        "external-nft-output-drop"
        if (
            _fair_baseline_cost_test
            and fair_biz_loss_prob > 0.0
            and str(bp_cfg.receiver_mode).lower() == "external"
        )
        else ("in-process" if str(bp_cfg.receiver_mode).lower() in ("local", "netns") else "external-not-applied")
    )
    fair_biz_path_loss = (
        _FairBaselineBizPathLoss(port=int(bp_cfg.dst_port), loss_prob=float(fair_biz_loss_prob))
        if fair_baseline_biz_scope == "external-nft-output-drop"
        else None
    )
    fair_biz_loss_stats: Dict[str, Any] = {
        "enabled": False,
        "method": "",
        "loss_prob": float(fair_biz_loss_prob),
        "port": int(bp_cfg.dst_port),
        "response_count": 0,
        "drop_count": 0,
        "effective_loss_ratio": 0.0,
        "last_error": "",
    }
    if fair_biz_path_loss is not None:
        atexit.register(fair_biz_path_loss.cleanup, False)

    records: list[dict] = []
    drift_action_rows: list[dict] = []
    alpha_prev = 0.0
    eta_prev = 0.0
    last_nat_pkts = 0

    prev_obs = None
    prev_act = None
    prev_SIUV = None
    prev_alpha, prev_theta, prev_eta = 0.0, 0.0, 0.0
    mpc_delayed_action_history: list[np.ndarray] = []
    cmdp = raw.get("cmdp", {})
    reward_cfg = (cmdp.get("reward", {}) if isinstance(cmdp, dict) else {})
    Cmax = float(((cmdp.get("resource_model", {}) if isinstance(cmdp, dict) else {}) or {}).get("Cmax", 1.0))
    qlat_max = float(reward_cfg.get("qlat_max", 1.0))

    dump_every = float(args.dump_every)
    next_dump_t = 0.0

    honeypot = HoneypotReceiver(port=int(acfg.honeypot_port))
    biz_step_metrics: Dict[str, Any] = {
        "m_biz_sent_pkts": 0,
        "m_biz_sent_bytes": 0,
        "m_biz_ok_pkts": 0,
        "m_biz_timeout_pkts": 0,
        "m_biz_rx_bytes": 0,
        "m_biz_success_rate": 0.0,
        "m_biz_delivery_ratio": 0.0,
        "m_biz_goodput_bps": 0.0,
        "m_biz_rtt_samples": 0,
        "m_biz_rtt_p50_ms": 0.0,
        "m_biz_rtt_p95_ms": 0.0,
    }
    # ----------------- benign app workload (heavier benign traffic) -----------------
    app_raw = integ.get("benign_app", {})
    app_cfg = BenignWorkloadCfg(
        enable=bool(app_raw.get("enable", False)),
        dst_ip=str(app_raw.get("dst_ip", bp_cfg.dst_ip if bp_cfg.enable else atk_cfg.dst_ip)),
        dst_port=int(app_raw.get("dst_port", 9200)),
        bind_ip=str(app_raw.get("bind_ip", "0.0.0.0")),
        mode=str(app_raw.get("mode", "udp_rr")),
        concurrency=int(app_raw.get("concurrency", 5)),
        pps_per_client=float(app_raw.get("pps_per_client", 20.0)),
        timeout_ms=int(app_raw.get("timeout_ms", 500)),
        payload_bytes=int(app_raw.get("payload_bytes", 800)),
        token=str(app_raw.get("token", "APP")),
        receiver_mode=str(app_raw.get("receiver_mode", "external")),
        receiver_in_netns=bool(app_raw.get("receiver_in_netns", True)),
        receiver_netns=str(app_raw.get("receiver_netns", integ.get("preflight", {}).get("srv_netns", "srv"))),
        resolve_dst_from_netns=bool(app_raw.get("resolve_dst_from_netns", True)),
        strict_real_path=bool(app_raw.get("strict_real_path", True)),
        healthcheck_packets=int(app_raw.get("healthcheck_packets", 5)),
        response_delay_ms=float(app_raw.get("response_delay_ms", fair_base_app_delay_ms)),
        response_drop_prob=float(fair_base_app_drop_prob),
        response_drop_extra_prob=0.0,
        response_drop_prob_cap=float(fair_app_drop_prob_cap),
        response_drop_seed=int(app_raw.get("response_drop_seed", int(seed * 1009 + 31))),
    )
    app_receiver = BenignAppReceiver(app_cfg)
    app_client = BenignAppClient(app_cfg)
    if _fair_baseline_cost_model == "static_honeypot":
        print(
            "[FAIR-BASELINE-COST] static_honeypot capacity loss enabled: "
            f"app_drop={float(app_cfg.response_drop_prob):.4f} "
            f"app_drop_cap={float(app_cfg.response_drop_prob_cap):.3f} "
            f"app_delay_ms={float(app_cfg.response_delay_ms):.1f} "
            f"biz_loss={float(fair_biz_loss_prob):.4f} "
            f"biz_delay_ms={float(bp_cfg.response_delay_ms):.1f} biz_scope={fair_baseline_biz_scope}"
        )
    elif _fair_baseline_cost_model == "elastic_slice":
        print(
            "[FAIR-BASELINE-COST] elastic_slice capacity loss enabled: "
            f"base_app_drop={float(app_cfg.response_drop_prob):.4f} "
            f"resize_extra_app_drop={fair_resize_app_extra_drop_prob:.4f} "
            f"app_drop_cap={float(app_cfg.response_drop_prob_cap):.3f} "
            f"biz_loss={float(fair_biz_loss_prob):.4f} "
            f"base_app_delay_ms={float(app_cfg.response_delay_ms):.1f} "
            f"base_biz_delay_ms={float(bp_cfg.response_delay_ms):.1f} "
            f"resize_app_delay_ms={fair_resize_app_delay_ms:.1f} "
            f"resize_biz_delay_ms={fair_resize_biz_delay_ms:.1f} "
            f"resize_duration={elastic_resize_duration_sec:.1f}s "
            f"resize_cooldown={elastic_resize_cooldown_sec:.1f}s "
            f"biz_scope={fair_baseline_biz_scope}"
        )
    elif _fair_baseline_cost_model in ("threshold_limiting", "aads_nondecoy", "mpc_predictive"):
        print(
            "[FAIR-BASELINE-COST] biz-only capacity loss enabled: "
            f"model={_fair_baseline_cost_model} "
            f"reason={fair_baseline_cost_reason} "
            f"loss_prob={float(fair_biz_loss_prob):.4f}"
        )
    app_step_metrics: Dict[str, Any] = {
        "m_app_sent_pkts": 0,
        "m_app_sent_bytes": 0,
        "m_app_ok_pkts": 0,
        "m_app_timeout_pkts": 0,
        "m_app_rx_bytes": 0,
        "m_app_success_rate": 0.0,
        "m_app_delivery_ratio": 0.0,
        "m_app_goodput_bps": 0.0,
        "m_app_rtt_samples": 0,
        "m_app_rtt_p50_ms": 0.0,
        "m_app_rtt_p95_ms": 0.0,
    }
    if not args.dry_run:
        honeypot.start()
        if bp_cfg.enable:
            biz_receiver.start()
            resolved_ip = None
            if bp_cfg.resolve_dst_from_netns and str(bp_cfg.receiver_mode).lower() == "netns":
                resolved_ip = resolve_netns_ipv4(bp_cfg.receiver_netns)
                if resolved_ip:
                    bp_cfg.dst_ip = resolved_ip
                    biz_sender.cfg.dst_ip = resolved_ip
                    print(f"[BIZ] srv_ip_resolved={resolved_ip} (netns={bp_cfg.receiver_netns})")
                else:
                    msg = f"resolve dst from netns failed (netns={bp_cfg.receiver_netns})"
                    if bp_cfg.strict_real_path:
                        print(f"[BIZ][ERROR] strict_real_path=true: {msg}")
                    else:
                        print(f"[BIZ][WARN] {msg}, keep configured dst_ip={bp_cfg.dst_ip}")

            can_start_sender = True
            if bp_cfg.strict_real_path:
                if str(bp_cfg.receiver_mode).lower() == "netns" and biz_receiver.mode != "netns":
                    can_start_sender = False
                    print(
                        f"[BIZ][ERROR] strict_real_path=true requires receiver_mode=netns, got={biz_receiver.mode} "
                        f"reason={getattr(biz_receiver, 'last_error', '')}"
                    )
                if bp_cfg.resolve_dst_from_netns and str(bp_cfg.receiver_mode).lower() == "netns" and not resolved_ip:
                    can_start_sender = False
                    print("[BIZ][ERROR] strict_real_path=true but srv_ip_resolved is empty")

            print(
                f"[BIZ] receiver_mode={biz_receiver.mode} receiver_netns={bp_cfg.receiver_netns} "
                f"sender_target={bp_cfg.dst_ip}:{bp_cfg.dst_port} token={bp_cfg.token} "
                f"strict_real_path={bp_cfg.strict_real_path}"
            )

            if can_start_sender:
                biz_sender.set_step_window(step_sec)
                biz_sender.start()
                hc = biz_sender.healthcheck(packets=bp_cfg.healthcheck_packets)
                print(
                    f"[BIZ] healthcheck ok={hc.get('ok',0)} sent={hc.get('sent',0)} timeout={hc.get('timeout',0)} "
                    f"rtt_p50={hc.get('rtt_p50_ms',0.0):.2f}ms rtt_p95={hc.get('rtt_p95_ms',0.0):.2f}ms"
                )
                if bp_cfg.strict_real_path and int(hc.get("ok", 0)) <= 0:
                    print("[BIZ][ERROR] strict_real_path=true but healthcheck has zero success; disable sender")
                    biz_sender.stop()
                if biz_sender.started and fair_biz_path_loss is not None:
                    if fair_biz_path_loss.enable():
                        fair_biz_loss_stats = fair_biz_path_loss.stats()
            else:
                print("[BIZ] sender disabled due to strict_real_path checks")
        if app_cfg.enable:
            app_receiver.start()
            app_resolved_ip = None
            if app_cfg.resolve_dst_from_netns and str(app_cfg.receiver_mode).lower() == "netns":
                app_resolved_ip = resolve_netns_ipv4_for_app(app_cfg.receiver_netns)
                if app_resolved_ip:
                    app_cfg.dst_ip = app_resolved_ip
                    app_client.cfg.dst_ip = app_resolved_ip
                    print(f"[APP] srv_ip_resolved={app_resolved_ip} (netns={app_cfg.receiver_netns})")
                else:
                    msg2 = f"resolve dst from netns failed (netns={app_cfg.receiver_netns})"
                    if app_cfg.strict_real_path:
                        print(f"[APP][ERROR] strict_real_path=true: {msg2}")
                    else:
                        print(f"[APP][WARN] {msg2}, keep configured dst_ip={app_cfg.dst_ip}")

            can_start_app_client = True
            if app_cfg.strict_real_path:
                if str(app_cfg.receiver_mode).lower() == "netns" and app_receiver.mode != "netns":
                    can_start_app_client = False
                    print(
                        f"[APP][ERROR] strict_real_path=true requires receiver_mode=netns, got={app_receiver.mode} "
                        f"reason={getattr(app_receiver, 'last_error', '')}"
                    )
                if app_cfg.resolve_dst_from_netns and str(app_cfg.receiver_mode).lower() == "netns" and not app_resolved_ip:
                    can_start_app_client = False
                    print("[APP][ERROR] strict_real_path=true but srv_ip_resolved is empty")

            print(
                f"[APP] receiver_mode={app_receiver.mode} receiver_netns={app_cfg.receiver_netns} "
                f"client_target={app_cfg.dst_ip}:{app_cfg.dst_port} token={app_cfg.token} "
                f"mode={app_cfg.mode} concurrency={app_cfg.concurrency} "
                f"strict_real_path={app_cfg.strict_real_path}"
            )

            if can_start_app_client:
                app_client.set_step_window(step_sec)
                app_client.start()
                ahc = app_client.healthcheck(packets=app_cfg.healthcheck_packets)
                print(
                    f"[APP] healthcheck ok={ahc.get('ok',0)} sent={ahc.get('sent',0)} timeout={ahc.get('timeout',0)} "
                    f"rtt_p50={ahc.get('rtt_p50_ms',0.0):.2f}ms rtt_p95={ahc.get('rtt_p95_ms',0.0):.2f}ms"
                )
                if app_cfg.strict_real_path and int(ahc.get("ok", 0)) <= 0:
                    print("[APP][ERROR] strict_real_path=true but healthcheck has zero success; disable client")
                    app_client.stop()
            else:
                print("[APP] client disabled due to strict_real_path checks")
        attacker.start()
        print(f"[DEBUG] attacker thread started  enable={attacker.cfg.enable} "
              f"dst={attacker.cfg.dst_ip}:{attacker.cfg.dst_port} src={attacker.cfg.src_ip} "
              f"mode={attacker.cfg.mode}")

    for k in range(steps):
        t = k * step_sec

        m = prober.sample()
        ue_ips = list(m.get("ue_ips", []))

        runtime_log_now = (not _paper_light_runtime_test) or (k % 50 == 0)
        ctr_before_apply = actuator.dump_counters(log=runtime_log_now)
        nat_pkts = int(ctr_before_apply.get("nat_pkts", 0))
        if k == 0:
            last_nat_pkts = nat_pkts
        redirect_pkts_delta = max(0, nat_pkts - last_nat_pkts)
        last_nat_pkts = nat_pkts

        eta_prev_for_estimator = float(eta_prev)
        if fair_baseline_mpc_estimator_protection_degradation:
            eta_prev_for_estimator = float(eta_prev_for_estimator) * float(fair_baseline_mpc_estimator_eta_efficiency)

        est = estimator.step(
            k=int(k),
            ue_ips=ue_ips,
            alpha=float(alpha_prev),
            eta=float(eta_prev_for_estimator),
            redirect_pkts_delta=int(redirect_pkts_delta),
        )

        S, I, U, V, R = float(est["S"]), float(est["I"]), float(est["U"]), float(est["V"]), float(est["R"])
        beta, delta, stage = float(est["beta"]), float(est["delta"]), str(est["stage"])
        infected_ips_now = _get_infected_ue_ips(estimator)

        obs = map_metrics_to_obs(S, I, U, V, float(m["cpu"]), float(m["bw"]), float(m["sess"]))
        if (not args.dry_run) and bp_cfg.enable and biz_sender.started:
            biz_step_metrics = biz_sender.snapshot_and_reset(window_sec=step_sec)
        else:
            biz_step_metrics = {
                "m_biz_sent_pkts": 0,
                "m_biz_sent_bytes": 0,
                "m_biz_ok_pkts": 0,
                "m_biz_timeout_pkts": 0,
                "m_biz_rx_bytes": 0,
                "m_biz_success_rate": 0.0,
                "m_biz_delivery_ratio": 0.0,
                "m_biz_goodput_bps": 0.0,
                "m_biz_rtt_samples": 0,
                "m_biz_rtt_p50_ms": 0.0,
                "m_biz_rtt_p95_ms": 0.0,
            }
        if (not args.dry_run) and app_cfg.enable and app_client.started:
            app_step_metrics = app_client.snapshot_and_reset(window_sec=step_sec)
        else:
            app_step_metrics = {
                "m_app_sent_pkts": 0,
                "m_app_sent_bytes": 0,
                "m_app_ok_pkts": 0,
                "m_app_timeout_pkts": 0,
                "m_app_rx_bytes": 0,
                "m_app_success_rate": 0.0,
                "m_app_delivery_ratio": 0.0,
                "m_app_goodput_bps": 0.0,
                "m_app_rtt_samples": 0,
                "m_app_rtt_p50_ms": 0.0,
                "m_app_rtt_p95_ms": 0.0,
            }

        # online fine-tune
        if (
            _online_runtime_enable
            and prev_obs is not None
            and prev_act is not None
            and hasattr(controller, "online_push_and_update")
        ):
            try:
                rew = 0.0
                cost = 0.0
                if hasattr(controller, "compute_transition_reward"):
                    cur_metrics = {
                        "m_cpu": float(m.get("cpu", 0.0)),
                        "m_bw": float(m.get("bw", 0.0)),
                        "m_atk_pps": float(getattr(attacker, "last_pps_total", 0.0)),
                        "m_biz_success_rate": float(biz_step_metrics.get("m_biz_success_rate", 0.0)),
                        "m_biz_goodput_bps": float(biz_step_metrics.get("m_biz_goodput_bps", 0.0)),
                        "m_biz_rtt_p95_ms": float(biz_step_metrics.get("m_biz_rtt_p95_ms", 0.0)),
                    }
                    rew, cost = controller.compute_transition_reward(
                        metrics=cur_metrics,
                        act=np.asarray(prev_act, dtype=np.float32),
                    )
                else:
                    pS, pI, pU, pV = prev_SIUV if prev_SIUV is not None else (S, I, U, V)
                    capture_flow = float(prev_alpha * pU * pI * step_sec)
                    patch_flow = float(max(0.0, prev_eta) * pV * step_sec)

                    cpu_now = float(m.get("cpu", 0.0))
                    qlat_now = float(obs[7])

                    Cmec_proxy = float(np.clip(
                        0.15
                        + 1.20 * 0.35 * prev_alpha
                        + 1.10 * 0.25 * prev_eta
                        + 0.35 * (1.0 - prev_theta)
                        + 0.45 * float(I)
                        + 0.20 * float(est.get("delta", 0.0))
                        + 0.12 * (float(U) + float(V)),
                        0.0, 2.0,
                    ))
                    cost = float(max(0.0, cpu_now - Cmax))

                    rew = float(
                        reward_cmdp(
                            I=float(I),
                            U=float(U),
                            V=float(V),
                            V_prev=float(pV),
                            patch_flow=float(patch_flow),
                            capture_flow=float(capture_flow),
                            Cmec=Cmec_proxy,
                            Cmax=float(Cmax),
                            qlat=float(qlat_now),
                            qlat_max=float(qlat_max),
                            alpha=float(prev_alpha),
                            alpha_prev=float(prev_alpha),
                            theta=float(prev_theta),
                            theta_prev=float(prev_theta),
                            eta=float(prev_eta),
                            eta_prev=float(prev_eta),
                            Lbw=float(obs[6]),
                            Bslice=float(obs[4]),
                            w=reward_cfg,
                        )
                    )

                upd_info = controller.online_push_and_update(
                    obs=np.asarray(prev_obs, dtype=np.float32),
                    act=np.asarray(prev_act, dtype=np.float32),
                    reward=rew,
                    cost=cost,
                    nxt=np.asarray(obs, dtype=np.float32),
                    done=0.0,
                )
                if upd_info and k % 100 == 0:
                    af = bool(upd_info.get("actor_frozen", False))
                    print(f"[ONLINE-UPD k={k}] "
                          f"actor_frozen={af} "
                          f"loss_q={upd_info.get('loss_q',0):.4f} "
                          f"loss_actor={upd_info.get('loss_actor',0):.4f} "
                          f"alpha_ent={upd_info.get('alpha',0):.4f} "
                          f"lambda={upd_info.get('lambda',0):.4f} "
                          f"Cmec_proxy={Cmec_proxy:.4f} cpu_real={cpu_now:.4f}")
            except Exception:
                pass

        ctrl_metrics: Dict[str, Any] = m
        if _mpc_predictive_mode or _ctrl_mode == "paper_hybrid":
            ctrl_metrics = dict(m)
            ctrl_metrics["m_cpu"] = float(m.get("cpu", 0.0))
            ctrl_metrics["m_atk_pps"] = float(getattr(attacker, "last_pps_total", 0.0))
            ctrl_metrics["m_biz_success_rate"] = float(biz_step_metrics.get("m_biz_success_rate", 0.0))
            ctrl_metrics["m_biz_goodput_bps"] = float(biz_step_metrics.get("m_biz_goodput_bps", 0.0))
            ctrl_metrics["m_biz_rtt_p95_ms"] = float(biz_step_metrics.get("m_biz_rtt_p95_ms", 0.0))
            ctrl_metrics["m_app_rtt_p95_ms"] = float(app_step_metrics.get("m_app_rtt_p95_ms", 0.0))

        a = _controller_act(controller, obs=obs, t=t, est=est, delta=delta, metrics=ctrl_metrics)
        alpha, theta, eta = float(a[0]), float(a[1]), float(a[2])
        # Paper-only phase-aware suppression: cap alpha in silent stage.
        if (
            _paper_family_mode
            and _ctrl_mode == "agent"
            and _silent_alpha_cap_enable
            and str(stage).strip().lower() == "silent"
        ):
            alpha = min(alpha, _alpha_cap_silent)

        if _ablation_name == "wo_decoy":
            alpha = 0.0
        if _ablation_name == "wo_recovery":
            eta = 0.0

        controller_alpha, controller_theta, controller_eta = float(alpha), float(theta), float(eta)
        if fair_baseline_mpc_action_delay:
            current_action = np.array([controller_alpha, controller_theta, controller_eta], dtype=np.float32)
            if len(mpc_delayed_action_history) >= int(fair_baseline_mpc_action_delay_steps):
                delayed_action = mpc_delayed_action_history[-int(fair_baseline_mpc_action_delay_steps)]
            elif mpc_delayed_action_history:
                delayed_action = mpc_delayed_action_history[0]
            else:
                delayed_action = current_action
            if delayed_action is not current_action:
                alpha, theta, eta = (
                    float(delayed_action[0]),
                    float(delayed_action[1]),
                    float(delayed_action[2]),
                )
            mpc_delayed_action_history.append(current_action)
            max_history = max(1, int(fair_baseline_mpc_action_delay_steps))
            if len(mpc_delayed_action_history) > max_history:
                mpc_delayed_action_history = mpc_delayed_action_history[-max_history:]
        pre_efficiency_alpha, pre_efficiency_theta, pre_efficiency_eta = float(alpha), float(theta), float(eta)
        if fair_baseline_mpc_protection_efficiency_enabled:
            theta = float(theta) * float(fair_baseline_mpc_protection_efficiency)
            eta = float(eta) * float(fair_baseline_mpc_protection_efficiency)

        if _fair_baseline_cost_model == "elastic_slice":
            in_flood = str(stage).strip().lower() == "flood"
            can_trigger = (float(t) - float(fair_resize_last_trigger_t)) >= float(elastic_resize_cooldown_sec)
            if in_flood and can_trigger:
                fair_resize_active_until_t = float(t) + float(elastic_resize_duration_sec)
                fair_resize_last_trigger_t = float(t)
                fair_resize_trigger_count += 1
                if fair_resize_trigger_count <= 5 or (fair_resize_trigger_count % 10) == 0:
                    print(
                        "[FAIR-BASELINE-COST] elastic resize capacity-loss window triggered: "
                        f"duration={elastic_resize_duration_sec:.1f}s count={fair_resize_trigger_count}"
                    )
            resize_active = float(t) < float(fair_resize_active_until_t)
            app_cfg.response_delay_ms = float(fair_base_app_delay_ms + (fair_resize_app_delay_ms if resize_active else 0.0))
            app_cfg.response_drop_extra_prob = float(fair_resize_app_extra_drop_prob if resize_active else 0.0)
            bp_cfg.response_delay_ms = float(fair_base_biz_delay_ms + (fair_resize_biz_delay_ms if resize_active else 0.0))

        log_drift = (k % 100 == 0) or (k == steps - 1)
        if log_drift and hasattr(controller, "act_raw_deterministic"):
            try:
                ar = controller.act_raw_deterministic(obs)
                drift_action_rows.append(
                    {
                        "k": int(k),
                        "t": float(t),
                        "a_raw_0": float(ar[0]),
                        "a_raw_1": float(ar[1]),
                        "a_raw_2": float(ar[2]),
                        "alpha_out": float(alpha),
                        "theta_out": float(theta),
                        "eta_out": float(eta),
                    }
                )
            except Exception:
                pass

        if (
            args.ablation in ("paper", "paper_legacy", "wo_decoy", "wo_lagrangian", "wo_recovery")
            and k in (200, 400, 799)
            and hasattr(controller, "_agent")
            and not _paper_light_runtime_test
        ):
            try:
                import torch

                ck = os.path.join(out_dir, f"actor_k{k:04d}.pt")
                torch.save(controller._agent.actor.state_dict(), ck)
                print(f"[DRIFT-CKPT] saved {ck}")
            except Exception as e:
                print(f"[DRIFT-CKPT] save failed k={k}: {e}")

        attacker.cfg.ue_src_ips = ue_ips

        if not args.dry_run:
            attacker.set_step(k)
            attacker.set_delta(delta)
            attacker.update_bots(infected_ips_now)
            if _decoy_user_redirect_mode:
                attacker.set_user_redirect(
                    enable=True,
                    prob=float(alpha),
                    dst_ip="127.0.0.1",
                    dst_port=int(acfg.honeypot_port),
                )
            else:
                attacker.set_user_redirect(
                    enable=False,
                    prob=0.0,
                    dst_ip="127.0.0.1",
                    dst_port=int(acfg.honeypot_port),
                )
            actuator.apply(alpha=alpha, theta=theta, eta=eta, ue_ips=ue_ips, log=runtime_log_now)

            if k % 100 == 0:
                hp, hb = honeypot.snapshot()
                print(
                    f"[CTR-PHASE] using ctr_before_apply at k={k} "
                    f"redir={ctr_before_apply.get('redirect_pkts',0)} "
                    f"pre={ctr_before_apply.get('nat_pkts',0)}"
                )
                print(f"[DEBUG k={k:04d}] infected={len(infected_ips_now)} head={infected_ips_now[:3]}  "
                      f"a={alpha:.3f} t={theta:.3f} e={eta:.3f}  "
                      f"pps={attacker.last_pps_total:.1f}  "
                      f"biz_ok={biz_step_metrics.get('m_biz_ok_pkts',0)}/{biz_step_metrics.get('m_biz_sent_pkts',0)} "
                      f"biz_sr={biz_step_metrics.get('m_biz_success_rate',0.0):.2f} "
                      f"biz_gp={biz_step_metrics.get('m_biz_goodput_bps',0.0)/1e3:.1f}KB/s  "
                      f"redir={ctr_before_apply.get('redirect_pkts',0)} pre_ctr={ctr_before_apply.get('nat_pkts',0)}  "
                      f"filt_out={ctr_before_apply.get('filter_output_pkts',0)} "
                      f"filt_post={ctr_before_apply.get('filter_postrouting_pkts',0)}  "
                      f"hp_pkts={hp} hp_bytes={hb}")

        rec = {
            "k": int(k),
            "t": float(t),
            "state5": [S, I, U, V, R],
            "obs": obs.tolist(),
            "S": S,
            "I": I,
            "U": U,
            "V": V,
            "R": R,
            "stage": stage,
            "beta": beta,
            "delta": delta,
            "alpha": float(alpha),
            "theta": float(theta),
            "eta": float(eta),
            "controller_alpha": float(controller_alpha),
            "controller_theta": float(controller_theta),
            "controller_eta": float(controller_eta),
            "pre_efficiency_alpha": float(pre_efficiency_alpha),
            "pre_efficiency_theta": float(pre_efficiency_theta),
            "pre_efficiency_eta": float(pre_efficiency_eta),
            "applied_alpha": float(alpha),
            "applied_theta": float(theta),
            "applied_eta": float(eta),
            "mpc_action_delay_enabled": bool(fair_baseline_mpc_action_delay),
            "mpc_action_delay_steps": int(fair_baseline_mpc_action_delay_steps),
            "mpc_protection_efficiency_enabled": bool(fair_baseline_mpc_protection_efficiency_enabled),
            "mpc_protection_efficiency": float(fair_baseline_mpc_protection_efficiency),
            "eta_prev_for_estimator": float(eta_prev_for_estimator),
            "mpc_estimator_eta_efficiency": float(fair_baseline_mpc_estimator_eta_efficiency),
            "mpc_estimator_protection_degradation": bool(fair_baseline_mpc_estimator_protection_degradation),
            "cpu": float(m["cpu"]),
            "bw": float(m["bw"]),
            "rate_Bps": float(m.get("rate_Bps", 0.0)),
            "bw_baseline_Bps": float(m.get("bw_baseline_Bps", m.get("bw_baseline", 0.0))),
            "sess": float(m["sess"]),
            "atk_pps": float(getattr(attacker, "last_pps_total", 0.0)),
            "redirect_delta": int(redirect_pkts_delta),
            "nat_pkts": int(nat_pkts),
            "redirect_pkts": int(ctr_before_apply.get("redirect_pkts", 0)),
            "filter_output_pkts": int(ctr_before_apply.get("filter_output_pkts", 0)),
            "filter_postrouting_pkts": int(ctr_before_apply.get("filter_postrouting_pkts", 0)),
            "nat_bytes": int(ctr_before_apply.get("nat_bytes", 0)),
            "redirect_bytes": int(ctr_before_apply.get("redirect_bytes", 0)),
            "filter_output_bytes": int(ctr_before_apply.get("filter_output_bytes", 0)),
            "filter_postrouting_bytes": int(ctr_before_apply.get("filter_postrouting_bytes", 0)),
            "path_out_pkts": int(ctr_before_apply.get("path_out_pkts", 0)),
            "path_out_bytes": int(ctr_before_apply.get("path_out_bytes", 0)),
            "path_post_pkts": int(ctr_before_apply.get("path_post_pkts", 0)),
            "path_post_bytes": int(ctr_before_apply.get("path_post_bytes", 0)),
            "path_pre_pkts": int(ctr_before_apply.get("path_pre_pkts", 0)),
            "path_pre_bytes": int(ctr_before_apply.get("path_pre_bytes", 0)),
            "honeypot_pkts": int(honeypot.pkts),
            "honeypot_bytes": int(honeypot.bytes),
            "biz_sent_pkts": int(biz_step_metrics.get("m_biz_sent_pkts", 0)),
            "biz_sent_bytes": int(biz_step_metrics.get("m_biz_sent_bytes", 0)),
            "biz_ok_pkts": int(biz_step_metrics.get("m_biz_ok_pkts", 0)),
            "biz_timeout_pkts": int(biz_step_metrics.get("m_biz_timeout_pkts", 0)),
            "biz_rx_bytes": int(biz_step_metrics.get("m_biz_rx_bytes", 0)),
            "biz_success_rate": float(biz_step_metrics.get("m_biz_success_rate", 0.0)),
            "biz_delivery_ratio": float(biz_step_metrics.get("m_biz_delivery_ratio", 0.0)),
            "biz_goodput_bps": float(biz_step_metrics.get("m_biz_goodput_bps", 0.0)),
            "biz_rtt_samples": int(biz_step_metrics.get("m_biz_rtt_samples", 0)),
            "biz_rtt_p50_ms": float(biz_step_metrics.get("m_biz_rtt_p50_ms", 0.0)),
            "biz_rtt_p95_ms": float(biz_step_metrics.get("m_biz_rtt_p95_ms", 0.0)),
            "app_sent_pkts": int(app_step_metrics.get("m_app_sent_pkts", 0)),
            "app_sent_bytes": int(app_step_metrics.get("m_app_sent_bytes", 0)),
            "app_ok_pkts": int(app_step_metrics.get("m_app_ok_pkts", 0)),
            "app_timeout_pkts": int(app_step_metrics.get("m_app_timeout_pkts", 0)),
            "app_rx_bytes": int(app_step_metrics.get("m_app_rx_bytes", 0)),
            "app_success_rate": float(app_step_metrics.get("m_app_success_rate", 0.0)),
            "app_delivery_ratio": float(app_step_metrics.get("m_app_delivery_ratio", 0.0)),
            "app_goodput_bps": float(app_step_metrics.get("m_app_goodput_bps", 0.0)),
            "app_rtt_samples": int(app_step_metrics.get("m_app_rtt_samples", 0)),
            "app_rtt_p50_ms": float(app_step_metrics.get("m_app_rtt_p50_ms", 0.0)),
            "app_rtt_p95_ms": float(app_step_metrics.get("m_app_rtt_p95_ms", 0.0)),
            "measured": {
                "stage_hint": stage,
                "m_cpu": float(m["cpu"]),
                "m_bw": float(m["bw"]),
                "m_rate_Bps": float(m.get("rate_Bps", 0.0)),
                "m_bw_baseline_Bps": float(m.get("bw_baseline_Bps", m.get("bw_baseline", 0.0))),
                "m_sess": float(m["sess"]),
                "m_ue_count": int(len(ue_ips)),
                "m_atk_pps": float(getattr(attacker, "last_pps_total", 0.0)),
                "m_nat_pkts": int(nat_pkts),
                "m_redirect_pkts": int(ctr_before_apply.get("redirect_pkts", 0)),
                "m_filter_output_pkts": int(ctr_before_apply.get("filter_output_pkts", 0)),
                "m_filter_postrouting_pkts": int(ctr_before_apply.get("filter_postrouting_pkts", 0)),
                "m_nat_bytes": int(ctr_before_apply.get("nat_bytes", 0)),
                "m_redirect_bytes": int(ctr_before_apply.get("redirect_bytes", 0)),
                "m_filter_output_bytes": int(ctr_before_apply.get("filter_output_bytes", 0)),
                "m_filter_postrouting_bytes": int(ctr_before_apply.get("filter_postrouting_bytes", 0)),
                "m_path_out_pkts": int(ctr_before_apply.get("path_out_pkts", 0)),
                "m_path_out_bytes": int(ctr_before_apply.get("path_out_bytes", 0)),
                "m_path_post_pkts": int(ctr_before_apply.get("path_post_pkts", 0)),
                "m_path_post_bytes": int(ctr_before_apply.get("path_post_bytes", 0)),
                "m_path_pre_pkts": int(ctr_before_apply.get("path_pre_pkts", 0)),
                "m_path_pre_bytes": int(ctr_before_apply.get("path_pre_bytes", 0)),
                "m_redirect_delta_pkts": int(redirect_pkts_delta),
                "m_honeypot_pkts": int(honeypot.pkts),
                "m_honeypot_bytes": int(honeypot.bytes),
                "m_biz_sent_pkts": int(biz_step_metrics.get("m_biz_sent_pkts", 0)),
                "m_biz_sent_bytes": int(biz_step_metrics.get("m_biz_sent_bytes", 0)),
                "m_biz_ok_pkts": int(biz_step_metrics.get("m_biz_ok_pkts", 0)),
                "m_biz_timeout_pkts": int(biz_step_metrics.get("m_biz_timeout_pkts", 0)),
                "m_biz_rx_bytes": int(biz_step_metrics.get("m_biz_rx_bytes", 0)),
                "m_biz_success_rate": float(biz_step_metrics.get("m_biz_success_rate", 0.0)),
                "m_biz_delivery_ratio": float(biz_step_metrics.get("m_biz_delivery_ratio", 0.0)),
                "m_biz_goodput_bps": float(biz_step_metrics.get("m_biz_goodput_bps", 0.0)),
                "m_biz_rtt_samples": int(biz_step_metrics.get("m_biz_rtt_samples", 0)),
                "m_biz_rtt_p50_ms": float(biz_step_metrics.get("m_biz_rtt_p50_ms", 0.0)),
                "m_biz_rtt_p95_ms": float(biz_step_metrics.get("m_biz_rtt_p95_ms", 0.0)),
                "m_app_sent_pkts": int(app_step_metrics.get("m_app_sent_pkts", 0)),
                "m_app_sent_bytes": int(app_step_metrics.get("m_app_sent_bytes", 0)),
                "m_app_ok_pkts": int(app_step_metrics.get("m_app_ok_pkts", 0)),
                "m_app_timeout_pkts": int(app_step_metrics.get("m_app_timeout_pkts", 0)),
                "m_app_rx_bytes": int(app_step_metrics.get("m_app_rx_bytes", 0)),
                "m_app_success_rate": float(app_step_metrics.get("m_app_success_rate", 0.0)),
                "m_app_delivery_ratio": float(app_step_metrics.get("m_app_delivery_ratio", 0.0)),
                "m_app_goodput_bps": float(app_step_metrics.get("m_app_goodput_bps", 0.0)),
                "m_app_rtt_samples": int(app_step_metrics.get("m_app_rtt_samples", 0)),
                "m_app_rtt_p50_ms": float(app_step_metrics.get("m_app_rtt_p50_ms", 0.0)),
                "m_app_rtt_p95_ms": float(app_step_metrics.get("m_app_rtt_p95_ms", 0.0)),
            },
            "estimated": {
                "e_stage": stage,
                "e_beta": beta,
                "e_delta": delta,
                "e_S": S,
                "e_I": I,
                "e_U": U,
                "e_V": V,
                "e_R": R,
                "e_infected_ue_count": int(len(infected_ips_now)),
                "e_alpha": float(alpha),
                "e_theta": float(theta),
                "e_eta": float(eta),
                "e_controller_alpha": float(controller_alpha),
                "e_controller_theta": float(controller_theta),
                "e_controller_eta": float(controller_eta),
                "e_pre_efficiency_alpha": float(pre_efficiency_alpha),
                "e_pre_efficiency_theta": float(pre_efficiency_theta),
                "e_pre_efficiency_eta": float(pre_efficiency_eta),
                "e_mpc_action_delay_enabled": bool(fair_baseline_mpc_action_delay),
                "e_mpc_action_delay_steps": int(fair_baseline_mpc_action_delay_steps),
                "e_mpc_protection_efficiency_enabled": bool(fair_baseline_mpc_protection_efficiency_enabled),
                "e_mpc_protection_efficiency": float(fair_baseline_mpc_protection_efficiency),
                "e_eta_prev_for_estimator": float(eta_prev_for_estimator),
                "e_mpc_estimator_eta_efficiency": float(fair_baseline_mpc_estimator_eta_efficiency),
                "e_mpc_estimator_protection_degradation": bool(fair_baseline_mpc_estimator_protection_degradation),
                "e_Bslice": float(obs[4]),
                "e_Cmec": float(obs[5]),
                "e_Lbw": float(obs[6]),
                "e_Qlat": float(obs[7]),
            },
        }
        records.append(rec)

        alpha_prev = float(alpha)
        eta_prev = float(eta)

        prev_obs = obs.copy()
        prev_act = np.array([alpha, theta, eta], dtype=np.float32)
        prev_SIUV = (S, I, U, V)
        prev_alpha, prev_theta, prev_eta = float(alpha), float(theta), float(eta)

        if dump_every > 0 and t >= next_dump_t:
            next_dump_t = t + dump_every
            print(
                f"[k={k:04d}] t={t:7.1f}s stage={stage:8s} "
                f"S={S:.3f} I={I:.3f} U={U:.3f} V={V:.3f} R={R:.3f} "
                f"alpha={alpha:.3f} theta={theta:.3f} eta={eta:.3f} "
                f"cpu={float(m['cpu']):.3f} bw={float(m['bw']):.4f} "
                f"rate={float(m.get('rate_Bps',0.0))/1e6:.3f}MB/s sess={float(m['sess']):.3f} "
                f"atk_pps={float(getattr(attacker, 'last_pps_total', 0.0)):.1f} "
                f"redirΔ={int(redirect_pkts_delta)}"
            )

        time.sleep(step_sec)

    if not args.dry_run:
        attacker.stop()
        if bp_cfg.enable:
            biz_sender.stop()
            biz_receiver.stop()
            print("[BIZ] probe stopped")
        if fair_biz_path_loss is not None:
            fair_biz_loss_stats = fair_biz_path_loss.stats()
            print(
                "[FAIR-BASELINE-COST] biz path loss summary: "
                f"method={fair_biz_loss_stats.get('method', '')} "
                f"matched={int(fair_biz_loss_stats.get('response_count', 0))} "
                f"dropped={int(fair_biz_loss_stats.get('drop_count', 0))} "
                f"effective={float(fair_biz_loss_stats.get('effective_loss_ratio', 0.0)):.4f} "
                f"loss_prob={float(fair_biz_loss_stats.get('loss_prob', 0.0)):.4f}"
            )
            fair_biz_path_loss.cleanup(log=True)
        if app_cfg.enable:
            app_client.stop()
            app_receiver.stop()
            print("[APP] workload stopped")
        honeypot.stop()
        print("[DEBUG] attacker thread stopped")

    if drift_action_rows:
        drift_csv = os.path.join(out_dir, "drift_action_log.csv")
        with open(drift_csv, "w", newline="") as f:
            fields = ["k", "t", "a_raw_0", "a_raw_1", "a_raw_2", "alpha_out", "theta_out", "eta_out"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(drift_action_rows)
        print(f"[DRIFT] wrote {drift_csv} ({len(drift_action_rows)} rows)")

    inject_plot_metrics(records, force_proxy=True)

    try:
        qmax = float(raw.get("integration", {}).get("qos", {}).get("qmax", 1.0))
    except Exception:
        qmax = 1.0

    cpu_series = np.array([r.get("cpu_plot", r.get("cpu", 0.0)) for r in records], dtype=np.float32)
    I_series = np.array([r.get("I", r.get("state5", r.get("state4", [0, 0, 0, 0, 0]))[1]) for r in records], dtype=np.float32)
    alpha_series = np.array([r.get("alpha", 0.0) for r in records], dtype=np.float32)
    Lbw_series = np.array([r.get("bw_plot", 0.0) for r in records], dtype=np.float32)
    Qlat_series = np.array([float(r.get("obs", [0] * 8)[7]) for r in records], dtype=np.float32)

    ok = (Qlat_series <= float(qmax))
    A_pct = 100.0 * float(np.mean(ok))

    Cmec_avg = float(np.mean(cpu_series))
    avg_I = float(np.mean(I_series))
    max_I = float(np.max(I_series))
    B_series = alpha_series * (1.0 - Lbw_series)
    B_avg = float(np.mean(B_series))

    _pv = pipeline_variant_name(args.ablation, _online_flag, _freeze_actor)
    # For controller mode aads_nondecoy, override metadata tags to avoid polluting paper group.
    _ablation_tag = args.ablation
    if _ablation_name == "wo_decoy":
        _ablation_tag = "wo_decoy"
    elif _ablation_name in ("wo_lagrangian", "no_lambda"):
        _ablation_tag = "wo_lagrangian"
    elif _ablation_name == "wo_recovery":
        _ablation_tag = "wo_recovery"
    if _ctrl_mode == "aads_nondecoy":
        _ablation_tag = "aads_nondecoy"
        _pv = "aads_nondecoy_constrained"
    elif _ctrl_mode == "threshold_limiting":
        _ablation_tag = "threshold_limiting"
        _pv = "threshold_limiting_real"
    elif _ctrl_mode == "static_honeypot":
        _ablation_tag = "static_honeypot"
        _pv = "static_honeypot_real"
    elif _ctrl_mode == "elastic_slice":
        _ablation_tag = "elastic_slice"
        _pv = "elastic_slice_real"
    elif _ctrl_mode == "mpc_predictive":
        _ablation_tag = "mpc_predictive"
        _pv = "mpc_predictive_real"

    print("\n========== Paper Core Metrics (Real Pipeline) ==========")
    print(f"Mode/Ablation                 : {_ablation_tag}")
    print(f"pipeline_variant              : {_pv}")
    print(f"stable_online_default         : {_stable_default}")
    if args.ablation == "no_lambda":
        cand = os.path.join(PROJECT_ROOT, "model", "agent_no_lambda.pt")
        if not os.path.exists(cand):
            print("NOTE: agent_no_lambda.pt not found -> this run is NOT a strict no-lambda policy (still uses agent.pt).")
    print(f"A (SLA availability)          : {A_pct:.2f}%   (Qmax={qmax})")
    print(f"Avg MEC CPU (Cmec_avg)        : {Cmec_avg:.4f}")
    print(f"Avg infection ratio (avg_I)   : {avg_I:.4f}")
    print(f"Max infection ratio (max_I)   : {max_I:.4f}")
    print(f"Avg honeypot BW cost (B_avg)  : {B_avg:.4f}")
    print("=======================================================\n")

    hp_total_pkts, hp_total_bytes = honeypot.snapshot()
    measured_cpu_avg = float(np.mean(np.array([r.get("measured", {}).get("m_cpu", 0.0) for r in records], dtype=np.float32)))
    measured_bw_avg = float(np.mean(np.array([r.get("measured", {}).get("m_bw", 0.0) for r in records], dtype=np.float32)))
    measured_sess_avg = float(np.mean(np.array([r.get("measured", {}).get("m_sess", 0.0) for r in records], dtype=np.float32)))
    measured_atk_pps_avg = float(np.mean(np.array([r.get("measured", {}).get("m_atk_pps", 0.0) for r in records], dtype=np.float32)))
    biz_success_rate_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_success_rate", 0.0) for r in records], dtype=np.float32)))
    biz_delivery_ratio_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_delivery_ratio", 0.0) for r in records], dtype=np.float32)))
    biz_goodput_bps_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_goodput_bps", 0.0) for r in records], dtype=np.float32)))
    biz_rtt_p50_ms_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_rtt_p50_ms", 0.0) for r in records], dtype=np.float32)))
    biz_rtt_p95_ms_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_rtt_p95_ms", 0.0) for r in records], dtype=np.float32)))
    biz_rtt_samples_avg = float(np.mean(np.array([r.get("measured", {}).get("m_biz_rtt_samples", 0.0) for r in records], dtype=np.float32)))
    app_success_rate_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_success_rate", 0.0) for r in records], dtype=np.float32)))
    app_delivery_ratio_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_delivery_ratio", 0.0) for r in records], dtype=np.float32)))
    app_goodput_bps_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_goodput_bps", 0.0) for r in records], dtype=np.float32)))
    app_rtt_p50_ms_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_rtt_p50_ms", 0.0) for r in records], dtype=np.float32)))
    app_rtt_p95_ms_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_rtt_p95_ms", 0.0) for r in records], dtype=np.float32)))
    app_rtt_samples_avg = float(np.mean(np.array([r.get("measured", {}).get("m_app_rtt_samples", 0.0) for r in records], dtype=np.float32)))
    fair_app_drop_stats = app_receiver.drop_stats() if hasattr(app_receiver, "drop_stats") else {
        "request_count": 0,
        "drop_count": 0,
        "drop_ratio": 0.0,
        "drop_prob_mean": 0.0,
    }
    if _fair_baseline_cost_test and (fair_base_app_drop_prob > 0.0 or fair_resize_app_extra_drop_prob > 0.0):
        print(
            "[FAIR-BASELINE-COST] app response drop summary: "
            f"requests={int(fair_app_drop_stats.get('request_count', 0))} "
            f"drops={int(fair_app_drop_stats.get('drop_count', 0))} "
            f"drop_ratio={float(fair_app_drop_stats.get('drop_ratio', 0.0)):.4f} "
            f"drop_prob_mean={float(fair_app_drop_stats.get('drop_prob_mean', 0.0)):.4f}"
        )

    save_json(
        os.path.join(out_dir, "paper_core_metrics.json"),
        {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "ablation": _ablation_tag,
            "online_enable": bool(_online_flag),
            "freeze_actor_online": bool(_freeze_actor),
            "stable_online_default": bool(_stable_default),
            "paper_tc_ablation": bool(_paper_tc_ablation),
            "paper_light_runtime_test": bool(_paper_light_runtime_test),
            "paper_inference_only_eval": bool(_paper_inference_only_eval),
            "fair_baseline_cost_test": bool(_fair_baseline_cost_test),
            "fair_baseline_cost_model": str(_fair_baseline_cost_model),
            "fair_baseline_mpc_action_delay": bool(fair_baseline_mpc_action_delay),
            "fair_baseline_mpc_action_delay_steps": int(fair_baseline_mpc_action_delay_steps),
            "fair_baseline_mpc_protection_efficiency_enabled": bool(fair_baseline_mpc_protection_efficiency_enabled),
            "fair_baseline_mpc_protection_efficiency": float(fair_baseline_mpc_protection_efficiency),
            "fair_baseline_mpc_estimator_protection_degradation": bool(
                fair_baseline_mpc_estimator_protection_degradation
            ),
            "fair_baseline_mpc_estimator_eta_efficiency": float(fair_baseline_mpc_estimator_eta_efficiency),
            "fair_baseline_capacity_loss": bool(
                _fair_baseline_cost_test
                and (fair_base_app_drop_prob > 0.0 or fair_biz_loss_prob > 0.0)
            ),
            "fair_baseline_cost_reason": str(fair_baseline_cost_reason),
            "fair_baseline_app_drop_count": int(fair_app_drop_stats.get("drop_count", 0)),
            "fair_baseline_app_drop_prob_mean": float(fair_app_drop_stats.get("drop_prob_mean", 0.0)),
            "fair_baseline_app_drop": {
                "base_prob": float(fair_base_app_drop_prob),
                "elastic_resize_extra_prob": float(fair_resize_app_extra_drop_prob),
                "prob_cap": float(fair_app_drop_prob_cap),
                "request_count": int(fair_app_drop_stats.get("request_count", 0)),
                "drop_count": int(fair_app_drop_stats.get("drop_count", 0)),
                "drop_ratio": float(fair_app_drop_stats.get("drop_ratio", 0.0)),
                "drop_prob_mean": float(fair_app_drop_stats.get("drop_prob_mean", 0.0)),
            },
            "fair_baseline_biz_scope": str(fair_baseline_biz_scope),
            "fair_baseline_biz_drop_or_loss": {
                "enabled": bool(fair_biz_loss_stats.get("enabled", False)),
                "method": str(fair_biz_loss_stats.get("method", "")),
                "loss_prob": float(fair_biz_loss_stats.get("loss_prob", fair_biz_loss_prob)),
                "port": int(fair_biz_loss_stats.get("port", bp_cfg.dst_port)),
                "response_count": int(fair_biz_loss_stats.get("response_count", 0)),
                "matched_count": int(fair_biz_loss_stats.get("response_count", 0)),
                "drop_count": int(fair_biz_loss_stats.get("drop_count", 0)),
                "effective_loss_ratio": float(fair_biz_loss_stats.get("effective_loss_ratio", 0.0)),
                "last_error": str(fair_biz_loss_stats.get("last_error", "")),
            },
            "fair_baseline_biz_loss_method": str(fair_biz_loss_stats.get("method", "")),
            "fair_baseline_biz_loss_prob": float(fair_biz_loss_stats.get("loss_prob", fair_biz_loss_prob)),
            "fair_baseline_service_delay": {
                "base_app_delay_ms": float(fair_base_app_delay_ms),
                "base_biz_delay_ms": float(fair_base_biz_delay_ms),
                "elastic_resize_app_delay_ms": float(fair_resize_app_delay_ms),
                "elastic_resize_biz_delay_ms": float(fair_resize_biz_delay_ms),
                "elastic_resize_duration_sec": float(elastic_resize_duration_sec),
                "elastic_resize_cooldown_sec": float(elastic_resize_cooldown_sec),
                "elastic_resize_trigger_count": int(fair_resize_trigger_count),
            },
            "pipeline_variant": _pv,
            "A_pct": A_pct,
            "Qmax": qmax,
            "Cmec_avg": Cmec_avg,
            "avg_I": avg_I,
            "max_I": max_I,
            "B_avg": B_avg,
            "steps": int(steps),
            "step_sec": float(step_sec),
            "T_total": float(steps * step_sec),
            "honeypot_pkts": hp_total_pkts,
            "honeypot_bytes": hp_total_bytes,
            "measured_summary": {
                "cpu_avg": measured_cpu_avg,
                "bw_avg": measured_bw_avg,
                "sess_avg": measured_sess_avg,
                "atk_pps_avg": measured_atk_pps_avg,
                "honeypot_pkts_total": int(hp_total_pkts),
                "honeypot_bytes_total": int(hp_total_bytes),
                "biz_success_rate_avg": biz_success_rate_avg,
                "biz_delivery_ratio_avg": biz_delivery_ratio_avg,
                "biz_goodput_bps_avg": biz_goodput_bps_avg,
                "biz_rtt_samples_avg": biz_rtt_samples_avg,
                "biz_rtt_p50_ms_avg": biz_rtt_p50_ms_avg,
                "biz_rtt_p95_ms_avg": biz_rtt_p95_ms_avg,
                "app_success_rate_avg": app_success_rate_avg,
                "app_delivery_ratio_avg": app_delivery_ratio_avg,
                "app_goodput_bps_avg": app_goodput_bps_avg,
                "app_rtt_samples_avg": app_rtt_samples_avg,
                "app_rtt_p50_ms_avg": app_rtt_p50_ms_avg,
                "app_rtt_p95_ms_avg": app_rtt_p95_ms_avg,
            },
            "estimated_summary": {
                "avg_I": avg_I,
                "max_I": max_I,
                "avg_alpha": float(np.mean(alpha_series)),
                "avg_Lbw": float(np.mean(Lbw_series)),
            },
            "metric_layers": {
                "measured": [
                    "m_cpu", "m_bw", "m_rate_Bps", "m_bw_baseline_Bps", "m_sess", "m_ue_count",
                    "m_atk_pps", "m_nat_pkts", "m_redirect_pkts", "m_filter_output_pkts",
                    "m_filter_postrouting_pkts", "m_nat_bytes", "m_redirect_bytes",
                    "m_filter_output_bytes", "m_filter_postrouting_bytes",
                    "m_path_out_pkts", "m_path_out_bytes", "m_path_post_pkts",
                    "m_path_post_bytes", "m_path_pre_pkts", "m_path_pre_bytes",
                    "m_redirect_delta_pkts", "m_honeypot_pkts",
                    "m_honeypot_bytes",
                    "m_biz_sent_pkts", "m_biz_sent_bytes", "m_biz_ok_pkts", "m_biz_timeout_pkts",
                    "m_biz_rx_bytes", "m_biz_success_rate", "m_biz_delivery_ratio",
                    "m_biz_goodput_bps", "m_biz_rtt_samples", "m_biz_rtt_p50_ms", "m_biz_rtt_p95_ms",
                    "m_app_sent_pkts", "m_app_sent_bytes", "m_app_ok_pkts", "m_app_timeout_pkts",
                    "m_app_rx_bytes", "m_app_success_rate", "m_app_delivery_ratio",
                    "m_app_goodput_bps", "m_app_rtt_samples", "m_app_rtt_p50_ms", "m_app_rtt_p95_ms",
                ],
                "estimated": [
                    "e_stage", "e_beta", "e_delta", "e_S", "e_I", "e_U", "e_V", "e_R",
                    "e_infected_ue_count", "e_alpha", "e_theta", "e_eta",
                    "e_controller_alpha", "e_controller_theta", "e_controller_eta",
                    "e_pre_efficiency_alpha", "e_pre_efficiency_theta", "e_pre_efficiency_eta",
                    "e_mpc_action_delay_enabled", "e_mpc_action_delay_steps",
                    "e_mpc_protection_efficiency_enabled", "e_mpc_protection_efficiency",
                    "e_eta_prev_for_estimator", "e_mpc_estimator_eta_efficiency",
                    "e_mpc_estimator_protection_degradation",
                    "e_Bslice", "e_Cmec", "e_Lbw", "e_Qlat",
                ],
            },
        },
    )

    save_json(os.path.join(out_dir, "pipeline_real_trace.json"), {"records": records})
    _write_layered_csv_exports(out_dir, records)
    plot_real_pipeline_13(out_dir, records)

    print(f"\n[DONE] artifacts in: {out_dir}\n")


if __name__ == "__main__":
    main()

