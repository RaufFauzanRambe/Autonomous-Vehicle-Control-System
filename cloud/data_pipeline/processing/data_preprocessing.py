"""Unit conversion and payload flattening into canonical per-sensor records.

Consumes cleaned wire envelopes and emits *standardized records*: the
envelope metadata plus the payload flattened to top level in a canonical,
per-sensor-type form.  Unit conversions applied where appropriate:

* ``km/h → m/s`` for speed (``speed_kmh`` on the wire becomes
  ``speed_mps``; payloads already in m/s pass through);
* ``deg → rad`` companions for angular fields (``heading_rad``,
  ``fov_rad``, azimuth/elevation radians on radar tracks).

Unknown sensor types and payloads without a JSON object are rejected with
``None`` so the caller can route them to the deadletter topic.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

ENVELOPE_FIELDS = ("message_id", "vehicle_id", "sensor_id", "sensor_type",
                   "timestamp_ms", "sequence_number")


def kmh_to_ms(kmh: float) -> float:
    """Convert kilometers per hour to meters per second."""
    return kmh / 3.6


def deg_to_rad(degrees: float) -> float:
    """Convert degrees to radians."""
    return math.radians(degrees)


def _speed_mps(payload: Mapping[str, Any]) -> float | None:
    """Resolve speed in m/s, converting ``speed_kmh`` when that is what the wire carried."""
    if "speed_kmh" in payload:
        return kmh_to_ms(float(payload["speed_kmh"]))
    value = payload.get("speed_mps")
    return float(value) if isinstance(value, (int, float)) else None


def _camera(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical camera frame fields."""
    return {"frame_id": payload.get("frame_id"),
            "resolution_w": payload.get("resolution_w"),
            "resolution_h": payload.get("resolution_h"),
            "encoding": payload.get("encoding"), "bytes_b64": payload.get("bytes_b64"),
            "captured_at_ms": payload.get("captured_at_ms"),
            "exposure_us": payload.get("exposure_us"), "gain": payload.get("gain"),
            "fov_deg": payload.get("fov_deg"),
            "fov_rad": deg_to_rad(float(payload.get("fov_deg", 0.0))),
            "fps": payload.get("fps")}


def _lidar(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical LiDAR scan fields (points passed through unchanged)."""
    return {"scan_id": payload.get("scan_id"), "points": payload.get("points", []),
            "num_points": payload.get("num_points", 0), "rings": payload.get("rings"),
            "horizontal_fov_deg": payload.get("horizontal_fov_deg"),
            "horizontal_fov_rad": deg_to_rad(float(payload.get("horizontal_fov_deg", 0.0))),
            "vertical_fov_deg": payload.get("vertical_fov_deg"),
            "vertical_fov_rad": deg_to_rad(float(payload.get("vertical_fov_deg", 0.0))),
            "point_format": payload.get("point_format")}


def _radar(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical radar sweep fields with per-track radian companions."""
    tracks = []
    for track in payload.get("tracks", []):
        if not isinstance(track, Mapping):
            continue
        flat = dict(track)
        if isinstance(track.get("azimuth_deg"), (int, float)):
            flat["azimuth_rad"] = deg_to_rad(float(track["azimuth_deg"]))
        if isinstance(track.get("elevation_deg"), (int, float)):
            flat["elevation_rad"] = deg_to_rad(float(track["elevation_deg"]))
        tracks.append(flat)
    return {"sweep_id": payload.get("sweep_id"), "tracks": tracks}


def _gps(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical GPS fix fields (speed unit-normalized, heading in deg and rad)."""
    speed = _speed_mps(payload)
    return {"latitude": payload.get("latitude"), "longitude": payload.get("longitude"),
            "altitude_m": payload.get("altitude_m"), "fix_type": payload.get("fix_type"),
            "hdop": payload.get("hdop"), "satellites": payload.get("satellites"),
            "speed_mps": speed, "heading_deg": payload.get("heading_deg"),
            "heading_rad": deg_to_rad(float(payload.get("heading_deg", 0.0))),
            "accuracy_m": payload.get("accuracy_m")}


_HANDLERS = {"camera": _camera, "lidar": _lidar, "radar": _radar, "gps": _gps}


class DataPreprocessor:
    """Flatten and standardize cleaned records into canonical per-sensor dicts."""

    def preprocess(self, record: Mapping[str, Any]) -> dict[str, Any] | None:
        """Return the standardized record, or ``None`` if it cannot be standardized."""
        payload = record.get("payload")
        sensor_type = record.get("sensor_type")
        handler = _HANDLERS.get(str(sensor_type))
        if handler is None or not isinstance(payload, Mapping):
            return None
        standardized = {field: record.get(field) for field in ENVELOPE_FIELDS}
        standardized.update(handler(payload))
        return standardized

    def preprocess_batch(self, records: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Standardize many records, silently skipping the unstandardizable ones."""
        out = []
        for record in records:
            standardized = self.preprocess(record)
            if standardized is not None:
                out.append(standardized)
        return out
