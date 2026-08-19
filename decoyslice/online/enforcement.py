"""Abstract action-to-operation mapping corresponding to the prototype table.

The output is a data plan only.  No iptables, ip rule, tc, namespace, socket,
or subprocess code is provided here.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EnforcementPlan:
    diversion_probability: float
    suspicious_rate_kbps: int
    recovery_count: int


def build_plan(
    action: np.ndarray,
    alpha_eff: float,
    eligible_recovery_candidates: int,
    rate_min_kbps: int = 20,
    rate_max_kbps: int = 200,
) -> EnforcementPlan:
    alpha, theta, eta = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)
    probability = round(float(np.clip(alpha_eff, 0.0, 1.0)), 2)
    rate = rate_max_kbps - theta * (rate_max_kbps - rate_min_kbps)
    recovery_count = int(np.floor(eta * max(0, eligible_recovery_candidates) + 0.5))
    return EnforcementPlan(
        diversion_probability=probability,
        suspicious_rate_kbps=int(round(rate)),
        recovery_count=recovery_count,
    )
