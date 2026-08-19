"""Core metric calculations matching the paper's evaluation protocol."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AttackPressureMetrics:
    avg_I: float
    max_I: float


def attack_pressure(I: np.ndarray) -> AttackPressureMetrics:
    x = np.asarray(I, dtype=float)
    return AttackPressureMetrics(avg_I=float(np.mean(x)), max_I=float(np.max(x)))


def msdr_percent(malicious_bytes_in: np.ndarray, malicious_bytes_delivered: np.ndarray) -> float:
    """Estimator-independent malicious service delivery ratio (MSDR)."""
    incoming = float(np.sum(np.asarray(malicious_bytes_in, dtype=float)))
    delivered = float(np.sum(np.asarray(malicious_bytes_delivered, dtype=float)))
    return 0.0 if incoming <= 0.0 else 100.0 * delivered / incoming


def estimator_errors(estimate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    estimate = np.asarray(estimate, dtype=float)
    reference = np.asarray(reference, dtype=float)
    error = estimate - reference
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    bias = float(np.mean(error))
    ref_mean = float(np.mean(reference))
    nmae = 0.0 if abs(ref_mean) <= 1e-12 else 100.0 * mae / ref_mean
    return {"mae": mae, "rmse": rmse, "bias": bias, "nmae_percent": nmae}


def goodput_drop(reference_goodput: float, defended_goodput: float) -> float:
    if reference_goodput <= 0.0:
        return 0.0
    return float(max(0.0, 1.0 - defended_goodput / reference_goodput))


def cpu_cost_per_protected_byte(cpu_samples: np.ndarray, protected_bytes: float) -> float:
    if protected_bytes <= 0.0:
        return float("inf")
    return float(np.sum(np.asarray(cpu_samples, dtype=float)) / protected_bytes)


def constraint_safety(costs: np.ndarray, clipped: np.ndarray, dt: float, gamma: float = 0.99) -> dict[str, float]:
    c = np.maximum(np.asarray(costs, dtype=float), 0.0)
    clip_flags = np.asarray(clipped, dtype=bool)
    discounted = float(np.sum((gamma ** np.arange(len(c))) * c))
    violated = c > 0.0

    longest = run = 0
    for flag in violated:
        run = run + 1 if flag else 0
        longest = max(longest, run)

    return {
        "Jc": discounted,
        "violation_frequency": float(np.mean(violated)) if len(c) else 0.0,
        "max_consecutive_violation_sec": float(longest * dt),
        "max_one_step_violation": float(np.max(c)) if len(c) else 0.0,
        "clipping_rate": float(np.mean(clip_flags)) if len(clip_flags) else 0.0,
    }
