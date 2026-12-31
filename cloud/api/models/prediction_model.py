"""Trajectory prediction DTOs and the kinematic prediction engine.

The engine performs a constant-velocity extrapolation of the latest telemetry
record using a local flat-earth approximation: over a few tens of seconds and
city-scale distances, one degree of latitude is ``EARTH_M_PER_DEG_LAT``
meters and one degree of longitude shrinks by ``cos(lat)``. Heading is
measured clockwise from true north. This is a demo-grade model — production
would call the prediction service on port 8040 (see cloud_config.yaml).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.models.telemetry_model import TelemetryRecord

EARTH_M_PER_DEG_LAT = 111_320.0
MODEL_VERSION = "kinematic-1.0"

# Confidence decays linearly with the requested horizon: 0.95 at a 1 s
# horizon down to 0.05 at the maximum 60 s horizon.
_MIN_HORIZON_S = 1.0
_MAX_HORIZON_S = 60.0
_CONFIDENCE_AT_MIN = 0.95
_CONFIDENCE_AT_MAX = 0.05


class TrajectoryRequest(BaseModel):
    """Request body for POST /api/v1/predictions/{vehicle_id}/trajectory."""

    horizon_s: float = Field(default=10.0, ge=1.0, le=60.0, description="Prediction horizon in seconds (1-60).")
    step_s: float = Field(default=1.0, ge=0.5, le=5.0, description="Spacing between predicted points in seconds (0.5-5).")

    model_config = ConfigDict(json_schema_extra={"examples": [{"horizon_s": 10.0, "step_s": 1.0}]})

    @model_validator(mode="after")
    def _validate_step_fits(self) -> "TrajectoryRequest":
        """The step must not exceed the horizon, or no points would result."""
        if self.step_s > self.horizon_s:
            raise ValueError("step_s must not exceed horizon_s")
        return self


class TrajectoryPoint(BaseModel):
    """One predicted point on the vehicle's future path."""

    t_s: float = Field(description="Seconds after the reference fix.")
    lat: float = Field(description="Predicted latitude, decimal degrees.")
    lon: float = Field(description="Predicted longitude, decimal degrees.")
    speed_mps: float = Field(description="Assumed constant speed, meters/second.")
    heading_deg: float = Field(description="Assumed constant heading, degrees.")


class TrajectoryPrediction(BaseModel):
    """A predicted trajectory plus provenance metadata."""

    vehicle_id: str = Field(description="Vehicle the prediction was made for.")
    points: list[TrajectoryPoint] = Field(description="Predicted path points, ordered by t_s.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence, decaying with horizon.")
    horizon_s: float = Field(description="Requested horizon in seconds.")
    step_s: float = Field(description="Point spacing in seconds.")
    generated_at_ms: int = Field(description="Generation time, epoch milliseconds.")
    model_version: str = Field(default=MODEL_VERSION, description="Prediction model identifier.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "vehicle_id": "veh-a1b2",
                    "points": [{"t_s": 1.0, "lat": 37.77505, "lon": -122.41925, "speed_mps": 12.5, "heading_deg": 45.0}],
                    "confidence": 0.79,
                    "horizon_s": 10.0,
                    "step_s": 1.0,
                    "generated_at_ms": 1767196800000,
                    "model_version": "kinematic-1.0",
                },
            ],
        },
    )


def confidence_for_horizon(horizon_s: float) -> float:
    """Linear confidence decay from 0.95 (1 s horizon) to 0.05 (60 s)."""
    slope = (_CONFIDENCE_AT_MAX - _CONFIDENCE_AT_MIN) / (_MAX_HORIZON_S - _MIN_HORIZON_S)
    confidence = _CONFIDENCE_AT_MIN + slope * (horizon_s - _MIN_HORIZON_S)
    return round(min(_CONFIDENCE_AT_MIN, max(_CONFIDENCE_AT_MAX, confidence)), 3)


class PredictionEngine:
    """Constant-velocity kinematic extrapolation with per-vehicle history."""

    HISTORY_LIMIT_PER_VEHICLE = 25

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: dict[str, list[TrajectoryPrediction]] = {}

    def predict(self, telemetry: TelemetryRecord, horizon_s: float, step_s: float) -> TrajectoryPrediction:
        """Extrapolate a constant-velocity path from the latest telemetry."""
        lat0 = telemetry.position.lat
        lon0 = telemetry.position.lon
        speed = telemetry.speed_mps
        heading_rad = math.radians(telemetry.heading_deg)
        north_mps = speed * math.cos(heading_rad)
        east_mps = speed * math.sin(heading_rad)
        lon_scale = math.cos(math.radians(lat0))  # flat-earth longitude scaling

        points: list[TrajectoryPoint] = []
        elapsed_s = step_s
        while elapsed_s <= horizon_s + 1e-9:
            points.append(
                TrajectoryPoint(
                    t_s=round(elapsed_s, 3),
                    lat=round(lat0 + north_mps * elapsed_s / EARTH_M_PER_DEG_LAT, 6),
                    lon=round(lon0 + east_mps * elapsed_s / (EARTH_M_PER_DEG_LAT * lon_scale), 6),
                    speed_mps=speed,
                    heading_deg=telemetry.heading_deg,
                )
            )
            elapsed_s += step_s

        prediction = TrajectoryPrediction(
            vehicle_id=telemetry.vehicle_id,
            points=points,
            confidence=confidence_for_horizon(horizon_s),
            horizon_s=horizon_s,
            step_s=step_s,
            generated_at_ms=int(time.time() * 1000),
        )
        with self._lock:
            history = self._history.setdefault(telemetry.vehicle_id, [])
            history.append(prediction)
            overflow = len(history) - self.HISTORY_LIMIT_PER_VEHICLE
            if overflow > 0:
                del history[:overflow]
        return prediction

    def latest(self, vehicle_id: str) -> Optional[TrajectoryPrediction]:
        """Most recent prediction for a vehicle, if any."""
        with self._lock:
            history = self._history.get(vehicle_id)
            return history[-1].model_copy(deep=True) if history else None

    def history(self, vehicle_id: str, limit: int = 20) -> list[TrajectoryPrediction]:
        """Recent predictions for a vehicle, newest first."""
        with self._lock:
            history = self._history.get(vehicle_id, [])
            selected = [item.model_copy(deep=True) for item in history[-limit:]]
        return list(reversed(selected))

    def count(self, vehicle_id: Optional[str] = None) -> int:
        """Predictions stored for one vehicle, or across all vehicles."""
        with self._lock:
            if vehicle_id is None:
                return sum(len(items) for items in self._history.values())
            return len(self._history.get(vehicle_id, []))
