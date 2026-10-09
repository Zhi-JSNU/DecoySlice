#!/usr/bin/env python3
"""Run requested ablation experiments with multiple random seeds.

Ablations:
  1) wo_decoy       : alpha_t = 0; redirect/user-honeypot path disabled.
  2) wo_lagrangian  : vanilla SAC objective; no Lagrangian penalty/update.
  3) wo_recovery    : eta_t = 0; patch/recovery actuation disabled.

Default execution plan:
  3 ablations x 5 seeds = 15 sequential runs.

Outputs:
  1) Aggregate CSV, one row per ablation-seed run:
       results/ablation_metrics/ablation_core_metrics_by_seed.csv

  2) Per-ablation CSVs, one row per seed:
       results/ablation_metrics/wo_decoy_metrics_by_seed.csv
       results/ablation_metrics/wo_lagrangian_metrics_by_seed.csv
       results/ablation_metrics/wo_recovery_metrics_by_seed.csv

  3) Per-run one-row CSVs:
       results/ablation_metrics/<run_id>_<ablation>_seed<seed>_metrics.csv

  4) Derived seed config files for reproducibility:
       results/ablation_metrics/seed_configs/<base>__<ablation>__seed_<seed>.yaml

Important fixes in this version:
  - The runner never falls back to old historical run directories. If a run does
    not create a new paper_core_metrics.json, the suite fails instead of copying
    stale metrics.
  - Each generated seed config explicitly sets project.root to the current
    PROJECT_ROOT. This prevents relative paths from being resolved under
    results/ablation_metrics/seed_configs/ instead of the actual project root.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.utils import ensure_dir


@dataclass(frozen=True)
class AblationSpec:
    mode: str
    label: str
    description: str


ABLATIONS: List[AblationSpec] = [
    AblationSpec(
        mode="wo_decoy",
        label="w/o Decoy",
        description="alpha_t=0; disable abnormal-flow redirection to honeypot/decoy slice",
    ),
    AblationSpec(
        mode="wo_lagrangian",
        label="w/o Lagrangian",
        description="use vanilla SAC reward target; disable Lagrangian penalty/update",
    ),
    AblationSpec(
        mode="wo_recovery",
        label="w/o Recovery",
        description="eta_t=0; disable recovery/patch control",
    ),
]

CSV_FIELDS = [
    "timestamp",
    "ablation",
    "seed",
    "label",
    "description",
    "run_id",
    "run_dir",
    "seed_config",
    "avg_I",
    "max_I",
    "honeypot_pkts",
    "app_goodput_bps_avg",
    "cpu_avg",
    "returncode",
]


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _discover_run_dirs(artifact_root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(artifact_root, "pipeline-real-*")))


def _new_run_dirs(before: Iterable[str], after: Iterable[str]) -> List[str]:
    before_set = {os.path.abspath(x) for x in before}
    out = [x for x in after if os.path.abspath(x) not in before_set]
    out.sort(key=lambda p: os.path.getmtime(p))
    return out


def _latest_run_with_metrics(run_dirs: Iterable[str]) -> Optional[str]:
    candidates = [
        d for d in run_dirs
        if os.path.isfile(os.path.join(d, "paper_core_metrics.json"))
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(os.path.join(p, "paper_core_metrics.json")))
    return candidates[-1]


def _wait_for_new_metrics(created_dirs: Iterable[str], timeout_sec: float = 30.0) -> Optional[str]:
    """Wait briefly for paper_core_metrics.json in newly created dirs only.

    This intentionally does not inspect historical run directories.
    """
    deadline = time.time() + float(timeout_sec)
    created_dirs = list(created_dirs)

    while time.time() <= deadline:
        run_dir = _latest_run_with_metrics(created_dirs)
        if run_dir is not None:
            return run_dir
        time.sleep(1.0)

    return None


def _metric_float(metrics: Dict[str, Any], key: str, nested_key: Optional[str] = None) -> float:
    if nested_key is None:
        val = metrics.get(key, 0.0)
    else:
        val = metrics.get(key, {})
        if not isinstance(val, dict):
            val = {}
        val = val.get(nested_key, 0.0)
    try:
        return float(val)
    except Exception:
        return 0.0


def _metric_int(metrics: Dict[str, Any], key: str) -> int:
    try:
        return int(metrics.get(key, 0))
    except Exception:
        return 0


def _write_row_csv(path: str, row: Dict[str, Any], append: bool) -> None:
    ensure_dir(os.path.dirname(path))
    exists = os.path.isfile(path)
    mode = "a" if append else "w"

    with open(path, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if (not append) or (not exists):
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def _parse_seeds(seed_text: str) -> List[int]:
    seeds: List[int] = []
    for tok in re.split(r"[,\s]+", str(seed_text).strip()):
        if not tok:
            continue
        try:
            seeds.append(int(tok))
        except Exception as exc:
            raise ValueError(f"Invalid seed value: {tok!r}") from exc
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def _load_yaml_file(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("PyYAML is required to create per-seed config files.") from exc

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise RuntimeError(f"Config root must be a mapping: {path}")

    return data


def _dump_yaml_file(path: str, data: Dict[str, Any]) -> None:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("PyYAML is required to create per-seed config files.") from exc

    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _validate_ablation_config_data(data: Dict[str, Any], config_path: str) -> None:
    """Warn early if the selected config likely cannot produce app_goodput.

    Expected for fair paper experiments:

      integration:
        benign_app:
          enable: true

    If this is false or missing, run_pipeline_real.py will normally fill
    m_app_goodput_bps with zeros, and app_goodput_bps_avg will be 0.
    """
    benign_app = data.get("integration", {}).get("benign_app", {})
    if not isinstance(benign_app, dict) or not bool(benign_app.get("enable", False)):
        print(
            "[WARN] integration.benign_app.enable is not true. "
            "app_goodput_bps_avg will likely be 0. "
            f"config={config_path}",
            file=sys.stderr,
        )


def _make_seed_config(
    base_config_path: str,
    base_config_data: Dict[str, Any],
    seed_config_dir: str,
    ablation_mode: str,
    seed: int,
) -> str:
    """Create a derived config for one ablation-seed run.

    Only the top-level seed is changed for randomness.

    Crucial path fix:
      project.root is explicitly set to PROJECT_ROOT. Without this, a config
      generated under results/ablation_metrics/seed_configs/ can make
      src.config.load_config() treat results/ablation_metrics as the project
      root when the original root path in YAML does not exist on this machine.
      That causes run outputs to be written under the wrong artifact directory.
    """
    cfg_data = copy.deepcopy(base_config_data)

    cfg_data["seed"] = int(seed)

    project = cfg_data.get("project", {})
    if not isinstance(project, dict):
        project = {}
    project["root"] = PROJECT_ROOT
    cfg_data["project"] = project

    # Store lightweight provenance metadata without changing runtime logic.
    metadata = cfg_data.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    metadata.update(
        {
            "base_config": os.path.abspath(base_config_path),
            "ablation": ablation_mode,
            "seed": int(seed),
            "generated_by": "bin/run_requested_ablations_real.py",
            "project_root_for_paths": PROJECT_ROOT,
        }
    )
    cfg_data["metadata"] = metadata

    base_name = os.path.splitext(os.path.basename(base_config_path))[0]
    out_name = f"{base_name}__{ablation_mode}__seed_{seed}.yaml"
    out_path = os.path.join(seed_config_dir, out_name)

    _dump_yaml_file(out_path, cfg_data)
    return out_path


def _build_command(args: argparse.Namespace, mode: str, seed_config_path: str) -> List[str]:
    entry = os.path.join(PROJECT_ROOT, "bin", "run_pipeline_real.py")
    cmd = [
        sys.executable,
        entry,
        "--config",
        seed_config_path,
        "--ablation",
        mode,
        "--dump-every",
        str(args.dump_every),
    ]

    if args.dry_run:
        cmd.append("--dry-run")
    if args.no_paper_light_runtime_test:
        cmd.append("--no-paper-light-runtime-test")
    if args.no_paper_inference_only_eval:
        cmd.append("--no-paper-inference-only-eval")
    if args.extra_arg:
        cmd.extend(args.extra_arg)

    return cmd


def _empty_row(
    spec: AblationSpec,
    seed: int,
    seed_config_path: str,
    returncode: int,
) -> Dict[str, Any]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ablation": spec.mode,
        "seed": int(seed),
        "label": spec.label,
        "description": spec.description,
        "run_id": "",
        "run_dir": "",
        "seed_config": seed_config_path,
        "avg_I": "",
        "max_I": "",
        "honeypot_pkts": "",
        "app_goodput_bps_avg": "",
        "cpu_avg": "",
        "returncode": int(returncode),
    }


def _run_one(
    args: argparse.Namespace,
    spec: AblationSpec,
    seed: int,
    seed_config_path: str,
    output_csv: str,
) -> Dict[str, Any]:
    # Use the generated seed config itself to resolve artifact_dir. This is
    # safer than reusing the base config artifact_dir.
    seed_cfg = load_config(seed_config_path)
    artifact_root = seed_cfg.paths.artifact_dir
    ensure_dir(artifact_root)

    before = _discover_run_dirs(artifact_root)
    cmd = _build_command(args, spec.mode, seed_config_path)

    print("=" * 72)
    print(f"[ABLATION] {spec.label} ({spec.mode}) seed={seed}")
    print(f"[DESC] {spec.description}")
    print(f"[SEED-CONFIG] {seed_config_path}")
    print(f"[ARTIFACT-ROOT] {artifact_root}")
    print(f"[RUN-DIRS-BEFORE] {len(before)}")
    print("[CMD] " + " ".join(cmd))
    print("=" * 72)

    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)

    after = _discover_run_dirs(artifact_root)
    created = _new_run_dirs(before, after)

    print(f"[RUN-DIRS-AFTER] {len(after)}")
    print(f"[RUN-DIRS-CREATED] {len(created)}")
    for d in created:
        print(f"  [NEW-RUN-DIR] {d}")

    # Critical fix: only look at directories created by this run.
    # Never fall back to historical run directories.
    run_dir = _wait_for_new_metrics(created, timeout_sec=args.metrics_wait_timeout)

    if run_dir is None:
        row = _empty_row(
            spec=spec,
            seed=seed,
            seed_config_path=seed_config_path,
            returncode=proc.returncode if proc.returncode != 0 else 1000,
        )

        _write_row_csv(output_csv, row, append=True)
        ablation_csv = os.path.join(os.path.dirname(output_csv), f"{spec.mode}_metrics_by_seed.csv")
        _write_row_csv(ablation_csv, row, append=True)

        msg = (
            "No new run directory with paper_core_metrics.json was created for "
            f"ablation={spec.mode}, seed={seed}. "
            f"artifact_root={artifact_root}. "
            "Refusing to reuse old metrics. "
            "Check whether run_pipeline_real.py wrote outputs to a different artifact_dir "
            "or failed before writing paper_core_metrics.json."
        )
        print(f"[ERROR] {msg}", file=sys.stderr)

        if not args.continue_on_error:
            raise RuntimeError(msg)

        return row

    metrics_path = os.path.join(run_dir, "paper_core_metrics.json")
    metrics = _load_json(metrics_path)

    row: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ablation": spec.mode,
        "seed": int(seed),
        "label": spec.label,
        "description": spec.description,
        "run_id": str(metrics.get("run_id", os.path.basename(run_dir))),
        "run_dir": run_dir,
        "seed_config": seed_config_path,
        "avg_I": _metric_float(metrics, "avg_I"),
        "max_I": _metric_float(metrics, "max_I"),
        "honeypot_pkts": _metric_int(metrics, "honeypot_pkts"),
        "app_goodput_bps_avg": _metric_float(metrics, "measured_summary", "app_goodput_bps_avg"),
        "cpu_avg": _metric_float(metrics, "measured_summary", "cpu_avg"),
        "returncode": int(proc.returncode),
    }

    # Aggregate CSV: one row per ablation-seed run.
    _write_row_csv(output_csv, row, append=True)

    # Per-ablation CSV: one row per seed for the same ablation.
    ablation_csv = os.path.join(os.path.dirname(output_csv), f"{spec.mode}_metrics_by_seed.csv")
    _write_row_csv(ablation_csv, row, append=True)

    # Per-run one-row CSV.
    per_run_csv = os.path.join(
        os.path.dirname(output_csv),
        f"{row['run_id']}_{spec.mode}_seed{seed}_metrics.csv",
    )
    _write_row_csv(per_run_csv, row, append=False)

    print(f"[METRICS] json => {metrics_path}")
    print(f"[METRICS] per-run csv => {per_run_csv}")
    print(f"[METRICS] per-ablation csv => {ablation_csv}")
    print(f"[METRICS] aggregate csv => {output_csv}")

    if proc.returncode != 0 and not args.continue_on_error:
        raise SystemExit(proc.returncode)

    return row


def _remove_if_exists(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as exc:
        print(f"[WARN] failed to remove existing file: {path}; error={exc}", file=sys.stderr)


def _prepare_fresh_output_files(output_csv: str, ablations: Sequence[AblationSpec]) -> None:
    """Start a fresh aggregate/per-ablation CSV set for this suite run."""
    _remove_if_exists(output_csv)
    output_dir = os.path.dirname(output_csv)
    for spec in ablations:
        _remove_if_exists(os.path.join(output_dir, f"{spec.mode}_metrics_by_seed.csv"))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run requested ablations under multiple seeds and export CSV metrics."
    )
    ap.add_argument(
        "--config",
        default=os.path.join(PROJECT_ROOT, "conf", "experiment_paper_fair.yaml"),
        help="Base config. Default: <project>/conf/experiment_paper_fair.yaml",
    )
    ap.add_argument(
        "--seeds",
        default="1,2,3,4,5",
        help="Comma- or whitespace-separated random seeds. Default: 1,2,3,4,5",
    )
    ap.add_argument(
        "--output-csv",
        default=None,
        help=(
            "Aggregate CSV path. Default: "
            "<project>/results/ablation_metrics/ablation_core_metrics_by_seed.csv"
        ),
    )
    ap.add_argument(
        "--seed-config-dir",
        default=None,
        help=(
            "Directory for generated per-seed YAML configs. Default: "
            "<output-csv-dir>/seed_configs"
        ),
    )
    ap.add_argument(
        "--metrics-wait-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for paper_core_metrics.json in newly created run dirs. Default: 30",
    )
    ap.add_argument("--dry-run", action="store_true", help="Pass --dry-run to run_pipeline_real.py")
    ap.add_argument("--dump-every", type=float, default=5.0)
    ap.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue running later ablations/seeds after a failure",
    )
    ap.add_argument("--no-paper-light-runtime-test", action="store_true")
    ap.add_argument("--no-paper-inference-only-eval", action="store_true")
    ap.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed through to run_pipeline_real.py. "
            "Repeat for multiple arguments. For flags, use --extra-arg=--flag-name."
        ),
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    seeds = _parse_seeds(args.seeds)
    base_config_data = _load_yaml_file(args.config)
    _validate_ablation_config_data(base_config_data, args.config)

    output_csv = args.output_csv or os.path.join(
        PROJECT_ROOT,
        "results",
        "ablation_metrics",
        "ablation_core_metrics_by_seed.csv",
    )
    ensure_dir(os.path.dirname(output_csv))

    seed_config_dir = args.seed_config_dir or os.path.join(os.path.dirname(output_csv), "seed_configs")
    ensure_dir(seed_config_dir)

    _prepare_fresh_output_files(output_csv, ABLATIONS)

    print("=" * 72)
    print("[PLAN] requested ablation suite")
    print(f"[PROJECT-ROOT] {PROJECT_ROOT}")
    print(f"[BASE-CONFIG] {args.config}")
    print(f"[SEEDS] {','.join(str(x) for x in seeds)}")
    print(f"[RUNS] {len(ABLATIONS)} ablations x {len(seeds)} seeds = {len(ABLATIONS) * len(seeds)} runs")
    print(f"[CSV] {output_csv}")
    print(f"[SEED-CONFIG-DIR] {seed_config_dir}")
    print("=" * 72)

    rows: List[Dict[str, Any]] = []
    for spec in ABLATIONS:
        for seed in seeds:
            seed_config_path = _make_seed_config(
                base_config_path=args.config,
                base_config_data=base_config_data,
                seed_config_dir=seed_config_dir,
                ablation_mode=spec.mode,
                seed=seed,
            )
            rows.append(
                _run_one(
                    args=args,
                    spec=spec,
                    seed=seed,
                    seed_config_path=seed_config_path,
                    output_csv=output_csv,
                )
            )

    print("=" * 72)
    print("[DONE] requested multi-seed ablation suite completed")
    print(f"[CSV] aggregate by-seed csv => {output_csv}")
    for spec in ABLATIONS:
        print(
            "[CSV] per-ablation by-seed csv => "
            + os.path.join(os.path.dirname(output_csv), f"{spec.mode}_metrics_by_seed.csv")
        )

    for r in rows:
        print(
            f"  - {r.get('label')} seed={r.get('seed')}: "
            f"avg_I={r.get('avg_I')} "
            f"max_I={r.get('max_I')} "
            f"honeypot_pkts={r.get('honeypot_pkts')} "
            f"app_goodput_bps_avg={r.get('app_goodput_bps_avg')} "
            f"cpu_avg={r.get('cpu_avg')} "
            f"run_id={r.get('run_id')} "
            f"rc={r.get('returncode')}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

