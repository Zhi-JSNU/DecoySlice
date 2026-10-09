from __future__ import annotations

import os
import sys
import json
import copy
import shutil
import subprocess
from datetime import datetime

import yaml
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def log(msg: str) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[SENS {now}] {msg}", flush=True)


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def detect_reward_keys(reward: dict) -> dict:
    """
    兼容两套奖励字段命名：
    1) 论文式命名：w1, w4, w5
    2) 当前项目常用命名：w_infect, w_recover, w_qos_violate
    """
    if "w1" in reward and "w4" in reward and "w5" in reward:
        return {
            "infect": "w1",
            "recover": "w4",
            "qos": "w5",
        }

    if "w_infect" in reward and "w_recover" in reward and "w_qos_violate" in reward:
        return {
            "infect": "w_infect",
            "recover": "w_recover",
            "qos": "w_qos_violate",
        }

    raise KeyError(
        "Cannot detect reward weight keys. "
        "Expected either {w1,w4,w5} or {w_infect,w_recover,w_qos_violate} in cmdp.reward."
    )


def run_one_case(case_name: str, cfg_obj: dict, out_root: str) -> dict:
    case_dir = os.path.join(out_root, case_name)
    os.makedirs(case_dir, exist_ok=True)

    cfg_path = os.path.join(case_dir, "experiment.yaml")
    save_yaml(cfg_obj, cfg_path)

    env = os.environ.copy()
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "bin", "run_pipeline.py"), "--config", cfg_path]

    log(f"START case={case_name}")
    log(f"  config={cfg_path}")
    log(f"  cmd={' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)

    with open(os.path.join(case_dir, "stdout.txt"), "w", encoding="utf-8") as f:
        f.write(result.stdout or "")
    with open(os.path.join(case_dir, "stderr.txt"), "w", encoding="utf-8") as f:
        f.write(result.stderr or "")

    if result.returncode != 0:
        log(f"FAILED case={case_name}, returncode={result.returncode}")
        return {
            "case": case_name,
            "status": "failed",
            "returncode": result.returncode,
            "I_peak": None,
            "I_final": None,
            "Qlat_mean": None,
            "constraint_mean": None,
        }

    summary_path = os.path.join(PROJECT_ROOT, "logs", "artifacts", "pipeline", "eval_summary.json")
    if not os.path.exists(summary_path):
        log(f"MISSING SUMMARY case={case_name}, path={summary_path}")
        return {
            "case": case_name,
            "status": "missing_summary",
            "returncode": 0,
            "I_peak": None,
            "I_final": None,
            "Qlat_mean": None,
            "constraint_mean": None,
        }

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    shutil.copy2(summary_path, os.path.join(case_dir, "eval_summary.json"))

    pipeline_dir = os.path.join(PROJECT_ROOT, "logs", "artifacts", "pipeline")
    for fname in ["eval_compartment_trace.csv", "rl_trace.csv", "manifest.json"]:
        src = os.path.join(pipeline_dir, fname)
        if os.path.exists(src):
            try:
                shutil.copy2(src, os.path.join(case_dir, fname))
            except Exception:
                pass

    row = {
        "case": case_name,
        "status": "ok",
        "returncode": 0,
        "I_peak": summary.get("I_peak"),
        "I_final": summary.get("I_final"),
        "Qlat_mean": summary.get("Qlat_mean"),
        "constraint_mean": summary.get("constraint_mean"),
    }

    log(
        "DONE case={} | I_peak={} I_final={} Qlat_mean={} constraint_mean={}".format(
            case_name,
            row["I_peak"],
            row["I_final"],
            row["Qlat_mean"],
            row["constraint_mean"],
        )
    )
    return row


def main():
    base_cfg_path = os.path.join(PROJECT_ROOT, "conf", "experiment.yaml")
    base_cfg = load_yaml(base_cfg_path)

    out_root = os.path.join(PROJECT_ROOT, "logs", "artifacts", "reward_sensitivity")
    os.makedirs(out_root, exist_ok=True)

    log(f"PROJECT_ROOT={PROJECT_ROOT}")
    log(f"BASE_CONFIG={base_cfg_path}")
    log(f"OUTPUT_DIR={out_root}")

    reward = base_cfg["cmdp"]["reward"]
    reward_keys = detect_reward_keys(reward)

    infect_key = reward_keys["infect"]
    recover_key = reward_keys["recover"]
    qos_key = reward_keys["qos"]

    log(f"Detected reward keys: infect={infect_key}, recover={recover_key}, qos={qos_key}")

    base_infect = float(reward[infect_key])
    base_recover = float(reward[recover_key])
    base_qos = float(reward[qos_key])

    log(
        f"Base values: {infect_key}={base_infect}, "
        f"{recover_key}={base_recover}, {qos_key}={base_qos}"
    )

    cases = []

    key_map = [
        ("infect", infect_key, base_infect),
        ("recover", recover_key, base_recover),
        ("qos", qos_key, base_qos),
    ]

    total_cases = len(key_map) * 3
    case_idx = 0

    for semantic_name, actual_key, base_val in key_map:
        for factor in [0.5, 1.0, 1.5]:
            case_idx += 1
            cfg_case = copy.deepcopy(base_cfg)
            cfg_case["cmdp"]["reward"][actual_key] = round(base_val * factor, 6)
            case_name = f"{semantic_name}_{factor:.1f}x"

            log(
                f"[{case_idx}/{total_cases}] preparing case={case_name} | "
                f"{actual_key}={cfg_case['cmdp']['reward'][actual_key]}"
            )

            row = run_one_case(case_name, cfg_case, out_root)
            row["reward_key"] = actual_key
            row["weight_name"] = semantic_name
            row["weight_value"] = cfg_case["cmdp"]["reward"][actual_key]
            row["scale_factor"] = factor
            cases.append(row)

    df = pd.DataFrame(cases)
    csv_path = os.path.join(out_root, "reward_sensitivity_summary.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    log(f"SUMMARY CSV saved to: {csv_path}")
    ok_cnt = int((df["status"] == "ok").sum()) if "status" in df.columns else 0
    fail_cnt = len(df) - ok_cnt
    log(f"Finished all cases: total={len(df)}, ok={ok_cnt}, failed={fail_cnt}")


if __name__ == "__main__":
    main()

