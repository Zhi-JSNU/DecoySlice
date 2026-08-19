"""Interface for the paper's pre-calibrated, frozen telemetry-to-state estimator."""
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
from .telemetry import TelemetryState


@dataclass(frozen=True)
class FrozenStateEstimator:
    """Wrap a predictor calibrated on a disjoint trace before online evaluation.

    The fitted model/coefficients are deliberately external: the paper specifies
    the frozen-estimator protocol but the public core should not invent values that
    are not present in the manuscript.
    """
    predict_siuv: Callable[[np.ndarray], Sequence[float]]
    feature_mean: np.ndarray
    feature_scale: np.ndarray

    def estimate(
        self,
        raw_features: np.ndarray,
        Bslice: float,
        Ccpu: float,
        Lbw: float,
        Qlat: float,
    ) -> TelemetryState:
        z = np.asarray(raw_features, dtype=np.float64)
        scale = np.maximum(np.asarray(self.feature_scale, dtype=np.float64), 1e-8)
        z_norm = (z - np.asarray(self.feature_mean, dtype=np.float64)) / scale
        S, I, U, V = np.asarray(self.predict_siuv(z_norm), dtype=np.float64)
        S, I, U, V = np.clip([S, I, U, V], 0.0, 1.0)
        return TelemetryState(
            S=float(S), I=float(I), U=float(U), V=float(V),
            Bslice=float(Bslice), Ccpu=float(Ccpu), Lbw=float(Lbw), Qlat=float(Qlat),
        )
