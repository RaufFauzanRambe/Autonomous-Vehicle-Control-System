"""Traffic prediction service.

Forecasts short-term traffic conditions (speed, occupancy, congestion
level) from recent history using Holt's linear exponential smoothing — a
lightweight, deterministic forecasting core suited to the vehicle's
real-time compute budget.

The statistical core is wrapped with driving-domain semantics:

* congestion classification (free / flowing / dense / congested),
* trend detection (improving / stable / worsening),
* a confidence score derived from history length and volatility.

The service is intentionally dependency-free beyond NumPy so it can run
in the safety partition alongside the obstacle detector.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: (min speed km/h, level) — first matching threshold wins.
CONGESTION_THRESHOLDS: Tuple[Tuple[float, str], ...] = (
    (70.0, "free"),
    (40.0, "flowing"),
    (20.0, "dense"),
    (0.0, "congested"),
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "traffic_lstm_v2",
    "alpha": 0.5,                     # Holt level smoothing
    "beta": 0.25,                     # Holt trend smoothing
    "min_history": 3,
    "max_history": 60,
    "speed_range_kmh": (0.0, 140.0),
    "trend_epsilon_kmh": 2.0,         # dead-band for "stable"
}


@dataclass
class TrafficPrediction:
    """One forecast, valid for ``horizon_min`` minutes ahead."""

    horizon_min: int
    predicted_speed_kmh: float
    predicted_occupancy: Optional[float]
    congestion_level: str            # free | flowing | dense | congested
    trend: str                       # improving | stable | worsening
    confidence: float
    model: str = "holt_linear"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_min": self.horizon_min,
            "predicted_speed_kmh": round(self.predicted_speed_kmh, 2),
            "predicted_occupancy": (None if self.predicted_occupancy is None
                                    else round(self.predicted_occupancy, 3)),
            "congestion_level": self.congestion_level,
            "trend": self.trend,
            "confidence": round(self.confidence, 3),
            "model": self.model,
        }


class TrafficPredictionService:
    """Short-horizon traffic forecasting with domain semantics."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def predict(self,
                speed_history_kmh: Sequence[float],
                occupancy_history: Optional[Sequence[float]] = None,
                horizon_min: int = 5) -> TrafficPrediction:
        """Forecast traffic ``horizon_min`` minutes ahead.

        Raises ``ValueError`` for unusable input (too short, non-finite,
        out-of-range speeds) — this is a *precondition* failure, not a
        runtime fault, so raising is appropriate here.
        """
        speeds = self._sanitize(speed_history_kmh, "speed_history_kmh",
                                self.config["speed_range_kmh"])

        occupancy: Optional[float] = None
        if occupancy_history is not None and len(occupancy_history) > 0:
            occ_series = self._sanitize(occupancy_history, "occupancy_history",
                                        (0.0, 1.0))
            occupancy = self._holt_forecast(
                occ_series, horizon_min,
                float(self.config["alpha"]), float(self.config["beta"]),
            )[-1]

        forecast_series = self._holt_forecast(
            speeds, horizon_min,
            float(self.config["alpha"]), float(self.config["beta"]),
        )
        # Clamp to physical range — smoothing can overshoot slightly.
        lo, hi = self.config["speed_range_kmh"]
        predicted_speed = float(np.clip(forecast_series[-1], lo, hi))

        return TrafficPrediction(
            horizon_min=int(horizon_min),
            predicted_speed_kmh=predicted_speed,
            predicted_occupancy=occupancy,
            congestion_level=self.classify_congestion(predicted_speed),
            trend=self._classify_trend(speeds[-1], predicted_speed),
            confidence=self._confidence(speeds),
            model=str(self.config["model_name"]),
        )

    @staticmethod
    def classify_congestion(speed_kmh: float) -> str:
        """Map a predicted speed to a congestion level."""
        for threshold, level in CONGESTION_THRESHOLDS:
            if speed_kmh >= threshold:
                return level
        return "congested"  # pragma: no cover - guarded by (0.0, ...) entry

    # ------------------------------------------------------------------ #
    # Internals (static: unit-test targets)
    # ------------------------------------------------------------------ #
    def _sanitize(self, series: Sequence[float], name: str,
                  value_range: Tuple[float, float]) -> List[float]:
        if len(series) < int(self.config["min_history"]):
            raise ValueError(
                f"{name} needs at least {self.config['min_history']} samples, "
                f"got {len(series)}"
            )
        values = [float(v) for v in series][-int(self.config["max_history"]):]
        if any(not math.isfinite(v) for v in values):
            raise ValueError(f"{name} contains non-finite values")
        lo, hi = value_range
        if any(v < lo - 1e-9 or v > hi + 1e-9 for v in values):
            raise ValueError(f"{name} values outside [{lo}, {hi}]")
        return values

    @staticmethod
    def _holt_forecast(series: List[float], horizon: int,
                       alpha: float, beta: float) -> List[float]:
        """Holt's linear method: level + trend, forecast *horizon* steps."""
        if len(series) < 2:
            return [series[-1]] * max(1, horizon)
        level = series[0]
        trend = series[1] - series[0]
        for value in series[1:]:
            previous_level = level
            level = alpha * value + (1.0 - alpha) * (level + trend)
            trend = beta * (level - previous_level) + (1.0 - beta) * trend
        return [level + (step + 1) * trend for step in range(max(1, horizon))]

    def _classify_trend(self, current_kmh: float, predicted_kmh: float) -> str:
        epsilon = float(self.config["trend_epsilon_kmh"])
        delta = predicted_kmh - current_kmh
        if delta > epsilon:
            return "improving"
        if delta < -epsilon:
            return "worsening"
        return "stable"

    @staticmethod
    def _confidence(speeds: List[float]) -> float:
        """History-length bonus, penalized by volatility of changes."""
        length_factor = min(1.0, len(speeds) / 10.0)
        if len(speeds) < 2:
            return round(0.1, 3)
        volatility = float(np.std(np.diff(speeds)))
        penalty = min(0.5, volatility / 30.0)
        return round(max(0.1, length_factor * (1.0 - penalty)), 3)
