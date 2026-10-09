from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict

import yaml

from .utils import ensure_dir


@dataclass
class Paths:
    root: str
    logs_dir: str
    model_dir: str
    artifact_dir: str


@dataclass
class ExperimentConfig:
    raw: Dict[str, Any]
    paths: Paths


def load_config(cfg_path: str) -> ExperimentConfig:
    cfg_path = os.path.abspath(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg_dir = os.path.dirname(cfg_path)
    project_dir = os.path.abspath(os.path.join(cfg_dir, ".."))

    root = raw["project"].get("root", project_dir)
    if not os.path.exists(root):
        root = project_dir

    logs_dir = os.path.join(root, raw["project"]["logs_dir"])
    model_dir = os.path.join(root, raw["project"]["model_dir"])
    artifact_dir = os.path.join(root, raw["project"]["artifact_dir"])

    ensure_dir(logs_dir)
    ensure_dir(model_dir)
    ensure_dir(artifact_dir)

    return ExperimentConfig(
        raw=raw,
        paths=Paths(root=root, logs_dir=logs_dir, model_dir=model_dir, artifact_dir=artifact_dir),
    )









