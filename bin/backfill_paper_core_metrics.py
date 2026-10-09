#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))


BACKFILL_KEYS = [
    "service_outage_prob_attack",
    "cpu_cost_per_protected_byte",
    "biz_goodput_drop_ratio_mean",
    "invalid_run_flag",
    "invalid_reason",
    "postproc_notes",
]

MEASURED_EVAL_FIELDS = [
    "service_outage_prob_attack",
    "cpu_cost_per_protected_byte",
    "biz_goodput_drop_ratio_mean",
]

RUN_QUALITY_FIELDS = [
    "invalid_run_flag",
    "invalid_reason",
    "postproc_notes",
]


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr)


def _info(msg: str) -> None:
    print(f"[INFO] {msg}")


def _to_float_or_none(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except Exception:
        return None


def _to_str_or_none(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if s == "":
        return None
    return s


def _read_csv_map(path: str) -> Dict[str, Dict[str, Any]]:
    if not os.path.isfile(path):
        _warn(f"missing csv: {path}")
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rid = (row.get("run_id") or "").strip()
            if not rid:
                continue
            out[rid] = row
    return out


def _discover_run_dirs(artifact_root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(artifact_root, "pipeline-real-*")))


def _run_id_from_dir(d: str) -> str:
    return os.path.basename(d.rstrip("/"))


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def _save_json(path: str, data: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _dedup_join_notes(notes: List[Optional[str]]) -> Optional[str]:
    out: List[str] = []
    seen = set()
    for n in notes:
        if not n:
            continue
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    if not out:
        return None
    return "; ".join(out)


def _ensure_metric_layers(m: Dict[str, Any], run_id: str) -> None:
    """Best-effort: ensure metric_layers is a dict and contains two stable lists.

    - metric_layers["measured_eval"]: postprocessed run-level evaluation metrics
    - metric_layers["run_quality"]: run quality flags / postproc notes
    """
    ml = m.get("metric_layers")
    if not isinstance(ml, dict):
        if ml is None:
            _warn(f"{run_id}: metric_layers missing -> init dict")
        else:
            _warn(f"{run_id}: metric_layers not dict ({type(ml).__name__}) -> replace with dict")
        ml = {}
        m["metric_layers"] = ml

    def _set_layer_list(key: str, desired: List[str]) -> None:
        cur = ml.get(key)
        if cur is None:
            ml[key] = list(desired)
            return
        if not isinstance(cur, list):
            _warn(f"{run_id}: metric_layers[{key}] not list ({type(cur).__name__}) -> overwrite")
            ml[key] = list(desired)
            return
        # Keep idempotent & stable order: desired first, then any extras (dedup).
        extras: List[str] = []
        seen = set(desired)
        for x in cur:
            if not isinstance(x, str):
                continue
            s = x.strip()
            if not s or s in seen:
                continue
            seen.add(s)
            extras.append(s)
        ml[key] = list(desired) + extras

    _set_layer_list("measured_eval", MEASURED_EVAL_FIELDS)
    _set_layer_list("run_quality", RUN_QUALITY_FIELDS)


def _backfill_one(
    run_dir: str,
    outage_map: Dict[str, Dict[str, Any]],
    cost_map: Dict[str, Dict[str, Any]],
    benign_map: Dict[str, Dict[str, Any]],
    dry_run: bool,
) -> Tuple[str, bool, List[str]]:
    run_id = _run_id_from_dir(run_dir)
    metrics_path = os.path.join(run_dir, "paper_core_metrics.json")

    invalid_reasons: List[str] = []
    invalid_flag = 0

    if not os.path.isfile(metrics_path):
        invalid_flag = 1
        invalid_reasons.append("paper_core_metrics_missing")
        # Still return; cannot write file.
        return run_id, False, invalid_reasons

    try:
        m = _load_json(metrics_path)
    except Exception:
        invalid_flag = 1
        invalid_reasons.append("paper_core_metrics_json_parse_error")
        return run_id, False, invalid_reasons

    row_outage = outage_map.get(run_id)
    row_cost = cost_map.get(run_id)
    row_benign = benign_map.get(run_id)

    if (row_outage is None) and (row_cost is None) and (row_benign is None):
        invalid_flag = 1
        invalid_reasons.append("missing_all_postproc_rows")

    # Values: write None for NA/missing.
    service_outage_prob_attack = (
        _to_float_or_none(row_outage.get("service_outage_prob_attack")) if row_outage else None
    )
    cpu_cost_per_protected_byte = (
        _to_float_or_none(row_cost.get("cpu_cost_per_protected_byte")) if row_cost else None
    )
    biz_goodput_drop_ratio_mean = (
        _to_float_or_none(row_benign.get("biz_goodput_drop_ratio_mean")) if row_benign else None
    )

    # Distinguish "row missing from CSV" vs "row exists but value is empty/NA".
    benign_coverage_note: Optional[str] = None
    if row_benign is None:
        benign_coverage_note = "benign_impact_missing_row"
    elif _to_float_or_none(row_benign.get("biz_goodput_drop_ratio_mean")) is None:
        benign_coverage_note = "biz_goodput_drop_ratio_mean_not_applicable_or_empty"

    postproc_notes = _dedup_join_notes([
        _to_str_or_none(row_outage.get("notes")) if row_outage else None,
        _to_str_or_none(row_cost.get("notes")) if row_cost else None,
        _to_str_or_none(row_benign.get("notes")) if row_benign else None,
        benign_coverage_note,
    ])

    invalid_reason = "; ".join(invalid_reasons) if invalid_reasons else None

    # Always write keys (first-batch requirement).
    m["service_outage_prob_attack"] = service_outage_prob_attack
    m["cpu_cost_per_protected_byte"] = cpu_cost_per_protected_byte
    m["biz_goodput_drop_ratio_mean"] = biz_goodput_drop_ratio_mean
    m["invalid_run_flag"] = int(invalid_flag)
    m["invalid_reason"] = invalid_reason
    m["postproc_notes"] = postproc_notes

    # Keep metric_layers self-consistent (do not mix into measured_summary / estimated_summary).
    _ensure_metric_layers(m, run_id=run_id)

    if dry_run:
        return run_id, True, invalid_reasons

    try:
        _save_json(metrics_path, m)
        return run_id, True, invalid_reasons
    except PermissionError:
        return run_id, False, ["paper_core_metrics_write_permission_error"]
    except Exception:
        return run_id, False, ["paper_core_metrics_write_error"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill key post-processed metrics into each run's paper_core_metrics.json")
    ap.add_argument("--artifact-root", default=None, help="Artifact root directory (default: <PROJECT_ROOT>/logs/artifacts)")
    ap.add_argument("--service-outage-csv", default=None, help="Path to service_outage_runs.csv")
    ap.add_argument("--defense-cost-csv", default=None, help="Path to defense_cost_runs.csv")
    ap.add_argument("--benign-impact-csv", default=None, help="Path to benign_impact_runs.csv")
    ap.add_argument("--dry-run", action="store_true", help="Do not write json, only report actions")
    ap.add_argument("run_dirs", nargs="*", help="Optional run directories or globs (default: auto-discover pipeline-real-*)")
    args = ap.parse_args()

    artifact_root = args.artifact_root or os.path.join(PROJECT_ROOT, "logs", "artifacts")

    outage_csv = args.service_outage_csv or os.path.join(artifact_root, "service_outage_runs.csv")
    cost_csv = args.defense_cost_csv or os.path.join(artifact_root, "defense_cost_runs.csv")
    benign_csv = args.benign_impact_csv or os.path.join(artifact_root, "benign_impact_runs.csv")

    outage_map = _read_csv_map(outage_csv)
    cost_map = _read_csv_map(cost_csv)
    benign_map = _read_csv_map(benign_csv)

    if args.run_dirs:
        dirs: List[str] = []
        for d in args.run_dirs:
            if os.path.isdir(d):
                dirs.append(d)
            else:
                dirs.extend(sorted(glob.glob(d)))
        run_dirs = dirs
    else:
        run_dirs = _discover_run_dirs(artifact_root)

    if not run_dirs:
        _warn("no run directories found")
        sys.exit(1)

    wrote = 0
    skipped = 0
    invalid = 0

    for d in run_dirs:
        rid, ok, reasons = _backfill_one(
            run_dir=d,
            outage_map=outage_map,
            cost_map=cost_map,
            benign_map=benign_map,
            dry_run=bool(args.dry_run),
        )
        if not ok:
            skipped += 1
            _warn(f"[SKIP] {rid} ({'; '.join(reasons) if reasons else 'unknown'})")
            continue
        if reasons:
            invalid += 1
            _warn(f"[INVALID] {rid} ({'; '.join(reasons)})")
        wrote += 1

    _info(f"artifact_root={artifact_root}")
    _info(f"inputs: outage={outage_csv} cost={cost_csv} benign={benign_csv}")
    _info(f"runs_total={len(run_dirs)} wrote_or_dryrun={wrote} skipped={skipped} invalid_flagged={invalid}")
    if args.dry_run:
        _info("dry-run: no files were modified")


if __name__ == "__main__":
    main()

