"""Outlier detection: robust per-channel statistics plus physical plausibility.

Operates on standardized records (see
:mod:`data_pipeline.processing.data_preprocessing`).  Two detectors are
combined per record:

* **Per-channel robust z-score** — over a sliding window (default 50
  samples, minimum 8 before scoring), a value whose MAD-normalized
  deviation ``0.6745·|v − median| / MAD`` exceeds the threshold (3.5) is
  flagged.  Channels with zero dispersion are skipped.
* **Physical plausibility** — hard limits mirroring
  ``pipeline.outlier`` in ``cloud_config.yaml``: |speed| ≤ 60 m/s,
  |accel| ≤ 15 m/s² (computed from consecutive speeds of the same sensor),
  latitude ∈ [-90, 90], longitude ∈ [-180, 180].

:meth:`OutlierDetector.check` returns the record's reasons (empty when
plausible); :meth:`OutlierDetector.scan` filters a batch to the flagged
records.
"""

from __future__ import annotations

from collections import deque
from statistics import median
from typing import Any, Iterable, Mapping

MAX_SPEED_MPS = 60.0    # pipeline.outlier.max_speed_mps (cloud_config.yaml)
MAX_ACCEL_MPS2 = 15.0   # pipeline.outlier.max_accel_mps2 (cloud_config.yaml)
LAT_BOUNDS = (-90.0, 90.0)
LON_BOUNDS = (-180.0, 180.0)
Z_THRESHOLD = 3.5       # robust z-score threshold (MAD-based)
MIN_WINDOW = 8          # samples required before z-scoring applies
_CHANNEL_KEYS = ("latitude", "longitude", "altitude_m", "speed_mps", "heading_deg",
                 "range_m", "range_rate_mps", "azimuth_deg", "elevation_deg")


def median_abs_deviation(values: list[float]) -> float:
    """Median absolute deviation of a sample."""
    middle = median(values)
    return median([abs(value - middle) for value in values])


class OutlierDetector:
    """Sliding-window MAD z-scores + physical plausibility rules."""

    def __init__(self, window_size: int = 50, z_threshold: float = Z_THRESHOLD) -> None:
        self.window_size = window_size
        self.z_threshold = z_threshold
        self._windows: dict[str, deque[float]] = {}
        self._last_speed: dict[str, tuple[int, float]] = {}

    def check(self, record: Mapping[str, Any]) -> list[str]:
        """Check one standardized record; returns reasons (empty when plausible)."""
        reasons: list[str] = []
        sensor_key = f"{record.get('vehicle_id', '')}:{record.get('sensor_id', '')}"
        for key, value in record.items():
            if (key in _CHANNEL_KEYS and isinstance(value, (int, float))
                    and not isinstance(value, bool)):
                reasons.extend(self._channel_check(sensor_key, key, float(value)))
        reasons.extend(self._plausibility(record, sensor_key))
        return reasons

    def scan(self, records: Iterable[Mapping[str, Any]]) -> list[tuple[dict[str, Any], list[str]]]:
        """Return the flagged records paired with their reasons."""
        flagged: list[tuple[dict[str, Any], list[str]]] = []
        for record in records:
            reasons = self.check(record)
            if reasons:
                flagged.append((dict(record), reasons))
        return flagged

    def _channel_check(self, sensor_key: str, channel: str, value: float) -> list[str]:
        """Sliding-window robust z-score for one numeric channel."""
        channel_key = f"{sensor_key}:{channel}"
        window = self._windows.get(channel_key)
        if window is None:
            window = deque(maxlen=self.window_size)  # type: ignore[arg-type]
            self._windows[channel_key] = window
        window.append(value)
        if len(window) < MIN_WINDOW:
            return []
        sample = list(window)
        mad = median_abs_deviation(sample)
        if mad <= 0.0:  # constant channel: no dispersion, z-score undefined
            return []
        robust_z = 0.6745 * abs(value - median(sample)) / mad
        if robust_z > self.z_threshold:
            return [f"{channel}: robust z-score {robust_z:.1f} > {self.z_threshold}"]
        return []

    def _plausibility(self, record: Mapping[str, Any], sensor_key: str) -> list[str]:
        """Hard physical limits: speed, acceleration, latitude/longitude bounds."""
        reasons: list[str] = []
        speed = record.get("speed_mps")
        if isinstance(speed, (int, float)) and not isinstance(speed, bool):
            speed = float(speed)
            if abs(speed) > MAX_SPEED_MPS:
                reasons.append(f"speed {speed:.1f} exceeds {MAX_SPEED_MPS} m/s")
            timestamp = record.get("timestamp_ms")
            if isinstance(timestamp, int):
                reasons.extend(self._acceleration_check(sensor_key, timestamp, speed))
        latitude = record.get("latitude")
        if (isinstance(latitude, (int, float)) and not isinstance(latitude, bool)
                and not LAT_BOUNDS[0] <= latitude <= LAT_BOUNDS[1]):
            reasons.append(f"latitude {latitude} outside {LAT_BOUNDS}")
        longitude = record.get("longitude")
        if (isinstance(longitude, (int, float)) and not isinstance(longitude, bool)
                and not LON_BOUNDS[0] <= longitude <= LON_BOUNDS[1]):
            reasons.append(f"longitude {longitude} outside {LON_BOUNDS}")
        return reasons

    def _acceleration_check(self, sensor_key: str, timestamp_ms: int, speed_mps: float) -> list[str]:
        """|Δv/Δt| between consecutive speeds of one sensor against the limit."""
        previous = self._last_speed.get(sensor_key)
        self._last_speed[sensor_key] = (timestamp_ms, speed_mps)
        if previous is None:
            return []
        previous_ts, previous_speed = previous
        dt_s = (timestamp_ms - previous_ts) / 1000.0
        if dt_s <= 0.0:
            return []
        acceleration = abs(speed_mps - previous_speed) / dt_s
        if acceleration > MAX_ACCEL_MPS2:
            return [f"acceleration {acceleration:.1f} exceeds {MAX_ACCEL_MPS2} m/s²"]
        return []
