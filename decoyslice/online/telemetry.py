"""Telemetry/state structures used at one DecoySlice decision epoch.

No Prometheus fetch, /proc parsing, interface read, or shell command is included.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TelemetryState:
    S: float
    I: float
    U: float
    V: float
    Bslice: float
    Ccpu: float
    Lbw: float
    Qlat: float

    def vector(self) -> np.ndarray:
        return np.asarray(
            [self.S, self.I, self.U, self.V, self.Bslice, self.Ccpu, self.Lbw, self.Qlat],
            dtype=np.float32,
        )


def augment_with_previous_action(state: TelemetryState, previous_action: np.ndarray) -> np.ndarray:
    """s_tilde = (s_t, a_{t-1}); no attack-stage or elapsed-time feature is added."""
    prev = np.clip(np.asarray(previous_action, dtype=np.float32), 0.0, 1.0)
    if prev.shape != (3,):
        raise ValueError("previous_action must have shape (3,)")
    return np.concatenate([state.vector(), prev], axis=0)
