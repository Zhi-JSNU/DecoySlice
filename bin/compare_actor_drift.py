#!/usr/bin/env python3
"""
Offline compare: load saved actor state_dict checkpoints and print deterministic
[0,1]^3 actions on fixed representative observations (no env, no training).

Example:
  python3 bin/compare_actor_drift.py \\
    model/agent.pt \\
    logs/artifacts/pipeline-real-XXX/actor_k0200.pt \\
    logs/artifacts/pipeline-real-XXX/actor_k0400.pt \\
    logs/artifacts/pipeline-real-XXX/actor_k0799.pt
"""

from __future__ import annotations

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch

from src.sac_lagrangian import GaussianPolicy


def representative_obs() -> list[np.ndarray]:
    """Fixed 8-D obs [S,I,U,V,Bslice,Cmec,Lbw,Qlat] aligned with map_metrics_to_obs."""
    return [
        np.array([0.94, 0.02, 0.005, 0.0, 0.5, 0.6, 0.3, 0.5], dtype=np.float32),
        np.array([0.80, 0.16, 0.05, 0.02, 0.5, 0.85, 0.25, 0.6], dtype=np.float32),
        np.array([0.60, 0.35, 0.10, 0.05, 0.45, 0.95, 0.4, 0.7], dtype=np.float32),
        np.array([0.50, 0.50, 0.15, 0.08, 0.4, 1.0, 0.5, 0.85], dtype=np.float32),
        np.array([0.30, 0.65, 0.12, 0.10, 0.35, 1.1, 0.55, 0.9], dtype=np.float32),
    ]


def load_actor(path: str, device: torch.device) -> GaussianPolicy:
    ck = torch.load(path, map_location=device)
    net = GaussianPolicy(obs_dim=8, act_dim=3, hidden=256).to(device)
    if isinstance(ck, dict) and "actor" in ck and "backbone" not in ck:
        sd = ck["actor"]
    elif isinstance(ck, dict) and ("backbone" in ck or "mu" in ck):
        sd = ck
    else:
        sd = ck
    net.load_state_dict(sd)
    net.eval()
    return net


@torch.no_grad()
def act_raw(net: GaussianPolicy, obs: np.ndarray, device: torch.device) -> np.ndarray:
    o = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    mu, _ = net.forward(o)
    a_raw = torch.tanh(mu)
    a = 0.5 * (a_raw + 1.0)
    return a.squeeze(0).detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare deterministic actor outputs across checkpoints")
    ap.add_argument("checkpoints", nargs="+", help="Paths to actor .pt (state_dict or full actor dict)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    obs_list = representative_obs()

    print("Representative obs (5 rows): S I U V Bslice Cmec Lbw Qlat")
    for i, o in enumerate(obs_list):
        print(f"  #{i}: {np.array2string(o, precision=4, separator=',')}")
    print()

    labels = [os.path.basename(p) for p in args.checkpoints]
    col_width = max(12, max(len(s) for s in labels) + 2)

    header = f"{'obs':<6}" + "".join(f"{lab:<{col_width}}" for lab in labels)
    print(header)
    print("-" * len(header))

    nets: list[tuple[str, GaussianPolicy | None, str | None]] = []
    for path in args.checkpoints:
        if not os.path.isfile(path):
            nets.append((path, None, "missing"))
            continue
        try:
            nets.append((path, load_actor(path, device), None))
        except Exception as e:
            nets.append((path, None, str(e)))

    for oi, obs in enumerate(obs_list):
        row = f"{oi:<6}"
        for path, net, err in nets:
            if net is None:
                row += f"{'NA':<{col_width}}" if err == "missing" else f"ERR".ljust(col_width)
                continue
            try:
                a = act_raw(net, obs, device)
                row += f"[{a[0]:.3f},{a[1]:.3f},{a[2]:.3f}]".ljust(col_width)
            except Exception as e:
                row += f"ERR:{e!s}"[:col_width].ljust(col_width)
        print(row)

    print()
    print("Interpret: same obs across columns; compare a_raw triples for systematic drift.")


if __name__ == "__main__":
    main()
