"""Single-decision core for DecoySlice online closed-loop control."""
from dataclasses import dataclass
from typing import Callable
import numpy as np

from .telemetry import TelemetryState, augment_with_previous_action
from .enforcement import EnforcementPlan, build_plan
from ..model.action_mapping import ActionMapConfig, map_effective_controls


@dataclass
class ControllerMemory:
    previous_action: np.ndarray

    @classmethod
    def zero(cls) -> "ControllerMemory":
        return cls(previous_action=np.zeros(3, dtype=np.float32))


@dataclass(frozen=True)
class Decision:
    raw_action: np.ndarray
    effective_controls: dict[str, float]
    plan: EnforcementPlan


def decide_once(
    state: TelemetryState,
    memory: ControllerMemory,
    policy: Callable[[np.ndarray], np.ndarray],
    attack_intensity_proxy: float,
    alpha_resource_cap: float,
    eligible_recovery_candidates: int,
    mapping: ActionMapConfig = ActionMapConfig(),
) -> Decision:
    """Compute one decision without a timer, main loop, executor, or network I/O."""
    augmented = augment_with_previous_action(state, memory.previous_action)
    raw_action = np.clip(np.asarray(policy(augmented), dtype=np.float32), 0.0, 1.0)
    if raw_action.shape != (3,):
        raise ValueError("policy must return [alpha, theta, eta]")

    effective = map_effective_controls(
        raw_action,
        delta=float(attack_intensity_proxy),
        alpha_resource_cap=float(alpha_resource_cap),
        cfg=mapping,
    )
    plan = build_plan(
        action=raw_action,
        alpha_eff=effective["alpha_eff"],
        eligible_recovery_candidates=eligible_recovery_candidates,
    )
    memory.previous_action = raw_action.copy()
    return Decision(raw_action=raw_action, effective_controls=effective, plan=plan)
