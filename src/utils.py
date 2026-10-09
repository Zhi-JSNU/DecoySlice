from __future__ import annotations

import os
import json
import random
import subprocess
import csv
from dataclasses import dataclass
from typing import Any, Optional, Tuple, List

import numpy as np


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # type: ignore
        torch.backends.cudnn.benchmark = False  # type: ignore
    except Exception:
        pass


def clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def run_cmd(cmd: List[str], timeout_sec: Optional[int] = None, check: bool = False) -> Tuple[int, str, str]:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        return 124, out, err
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{err}")
    return p.returncode, out, err


def atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def save_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_csv(x: Any) -> str:
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float):
        return f"{x:.12g}"
    if isinstance(x, (int, bool)):
        return str(int(x))
    return str(x)


def append_csv_row(path: str, header: List[str], row: List[Any]) -> None:
    need_header = not os.path.exists(path)
    ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if need_header:
            w.writerow(header)
        w.writerow([_fmt_csv(v) for v in row])


@dataclass
class RunningMean:
    value: float = 0.0
    count: int = 0

    def update(self, x: float) -> float:
        self.count += 1
        self.value += (x - self.value) / self.count
        return self.value


def log(msg: str) -> None:
    print(msg, flush=True)



