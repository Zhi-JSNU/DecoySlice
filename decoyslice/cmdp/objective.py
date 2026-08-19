"""Paper-aligned CMDP reward and unified constraint cost."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RewardWeights:
    attack_pressure: float = 3.5
    cpu: float = 0.35
    smoothness: float = 0.03
    recovery: float = 2.0
    latency: float = 2.0


@dataclass(frozen=True)
class ConstraintWeights:
    cpu: float = 1.0
    bandwidth: float = 1.0
    latency: float = 1.0
    service_loss: float = 1.0
    decoy: float = 1.0


@dataclass(frozen=True)
class ConstraintLimits:
    cpu_max: float
    bandwidth_min: float
    latency_max: float
    service_loss_max: float
    decoy_max: float


def positive_part(x: float) -> float:
    return float(max(0.0, x))


def reward(
    I: float,
    cpu: float,
    action: np.ndarray,
    previous_action: np.ndarray,
    recovery_benefit: float,
    latency: float,
    cpu_max: float,
    latency_max: float,
    w: RewardWeights = RewardWeights(),
) -> float:
    a = np.asarray(action, dtype=float)
    a_prev = np.asarray(previous_action, dtype=float)
    smooth = float(np.abs(a - a_prev).sum())
    return float(
        -w.attack_pressure * I
        -w.cpu * positive_part(cpu - cpu_max)
        -w.smoothness * smooth
        +w.recovery * recovery_benefit
        -w.latency * positive_part(latency - latency_max)
    )


def constraint_cost(
    cpu: float,
    residual_bandwidth: float,
    latency: float,
    service_loss: float,
    decoy_occupancy: float,
    limits: ConstraintLimits,
    w: ConstraintWeights = ConstraintWeights(),
) -> float:
    return float(
        w.cpu * positive_part(cpu - limits.cpu_max)
        + w.bandwidth * positive_part(limits.bandwidth_min - residual_bandwidth)
        + w.latency * positive_part(latency - limits.latency_max)
        + w.service_loss * positive_part(service_loss - limits.service_loss_max)
        + w.decoy * positive_part(decoy_occupancy - limits.decoy_max)
    )
