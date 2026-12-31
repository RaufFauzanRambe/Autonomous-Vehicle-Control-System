"""Coordinate transforms: sensor frame → vehicle frame → world (ENU), WGS84 math.

Transforms used by the fusion pipeline, all implemented with stdlib ``math``
only.  Quaternions are ``(x, y, z, w)`` tuples — matching the wire schema in
``data_pipeline/schemas/vehicle_state_schema.json``:

* :class:`SensorCalibration` — per-sensor extrinsics (3×3 rotation +
  translation) for ``sensor → vehicle``;
* :class:`CoordinateTransformer` — ``vehicle → world`` in local ENU using
  the vehicle's ENU position and quaternion orientation, plus WGS84 → ECEF →
  ENU conversions with the correct ellipsoid constants
  (a = 6378137.0 m, 1/f = 298.257223563).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

Vec3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]

WGS84_A = 6378137.0                # semi-major axis (m)
WGS84_F = 1.0 / 298.257223563      # flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def v_add(a: Vec3, b: Vec3) -> Vec3:
    """Component-wise vector addition."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    """Component-wise vector subtraction."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, factor: float) -> Vec3:
    """Scale a vector by a scalar."""
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def dot(a: Vec3, b: Vec3) -> float:
    """Dot product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    """Cross product."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Vec3) -> float:
    """Euclidean norm."""
    return math.sqrt(dot(a, a))


def mat_vec(matrix: Sequence[Vec3], v: Vec3) -> Vec3:
    """Apply a 3×3 matrix (row tuples) to a vector."""
    return (dot(matrix[0], v), dot(matrix[1], v), dot(matrix[2], v))


def q_multiply(q1: Quaternion, q2: Quaternion) -> Quaternion:
    """Hamilton product of two ``(x, y, z, w)`` quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def q_conjugate(q: Quaternion) -> Quaternion:
    """Quaternion conjugate (inverse for unit quaternions)."""
    return (-q[0], -q[1], -q[2], q[3])


def q_normalize(q: Quaternion) -> Quaternion:
    """Normalize to a unit quaternion (identity fallback for zero norm)."""
    length = math.sqrt(sum(component * component for component in q))
    if length < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(component / length for component in q)  # type: ignore[return-value]


def q_rotate(q: Quaternion, v: Vec3) -> Vec3:
    """Rotate a vector by a unit quaternion: ``v + 2 q_vec × (q_vec × v + w v)``."""
    q_vec = (q[0], q[1], q[2])
    t = v_scale(cross(q_vec, v), 2.0)
    return v_add(v_add(v, v_scale(t, q[3])), cross(q_vec, t))


@dataclass(frozen=True)
class SensorCalibration:
    """Extrinsic calibration of one sensor: 3×3 rotation + translation."""

    sensor_id: str
    rotation: tuple[Vec3, Vec3, Vec3]
    translation: Vec3


def wgs84_to_ecef(lat_deg: float, lon_deg: float, altitude_m: float) -> Vec3:
    """Geodetic (WGS84 degrees, meters) → ECEF (meters)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    prime = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    return ((prime + altitude_m) * math.cos(lat) * math.cos(lon),
            (prime + altitude_m) * math.cos(lat) * math.sin(lon),
            (prime * (1.0 - WGS84_E2) + altitude_m) * math.sin(lat))


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """ECEF (meters) → geodetic (lat/lon degrees, altitude m), iterative latitude."""
    lon = math.degrees(math.atan2(y, x))
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        prime = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
        updated = math.atan2(z + WGS84_E2 * prime * math.sin(lat), p)
        if abs(updated - lat) < 1e-12:
            lat = updated
            break
        lat = updated
    prime = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat) ** 2)
    if abs(math.cos(lat)) < 1e-9:
        altitude = abs(z) / max(math.sin(lat), 1e-9) - prime * (1.0 - WGS84_E2)
    else:
        altitude = p / math.cos(lat) - prime
    return math.degrees(lat), lon, altitude


def _ecef_delta_to_enu(delta: Vec3, lat0: float, lon0: float) -> Vec3:
    """ECEF difference (meters) → ENU relative to a reference geodetic point."""
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    east = -sin_lon * delta[0] + cos_lon * delta[1]
    north = (-sin_lat * cos_lon * delta[0] - sin_lat * sin_lon * delta[1] + cos_lat * delta[2])
    up = (cos_lat * cos_lon * delta[0] + cos_lat * sin_lon * delta[1] + sin_lat * delta[2])
    return (east, north, up)


def _enu_to_ecef_delta(enu: Vec3, lat0: float, lon0: float) -> Vec3:
    """ENU (meters) → ECEF difference relative to a reference geodetic point."""
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    east, north, up = enu
    return (-sin_lon * east - sin_lat * cos_lon * north + cos_lat * cos_lon * up,
            cos_lon * east - sin_lat * sin_lon * north + cos_lat * sin_lon * up,
            cos_lat * north + sin_lat * up)


class CoordinateTransformer:
    """Chain sensor → vehicle → world (local ENU) transforms for one vehicle."""

    def __init__(self, calibration: SensorCalibration | None = None,
                 enu_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 enu_position: Vec3 = (0.0, 0.0, 0.0),
                 orientation: Quaternion = (0.0, 0.0, 0.0, 1.0)) -> None:
        self.calibration = calibration
        self.enu_position = enu_position
        self.orientation = q_normalize(orientation)
        self._origin_lat = math.radians(enu_origin[0])
        self._origin_lon = math.radians(enu_origin[1])
        self._origin_ecef = wgs84_to_ecef(enu_origin[0], enu_origin[1], enu_origin[2])

    def sensor_to_vehicle(self, point_sensor: Vec3) -> Vec3:
        """Sensor-frame point → vehicle frame: ``R·p + t`` (extrinsics)."""
        if self.calibration is None:
            raise ValueError("sensor_to_vehicle requires a SensorCalibration")
        rotated = mat_vec(self.calibration.rotation, point_sensor)
        return v_add(rotated, self.calibration.translation)

    def vehicle_to_world(self, point_vehicle: Vec3) -> Vec3:
        """Vehicle-frame point → world ENU: rotate by orientation, translate."""
        rotated = q_rotate(self.orientation, point_vehicle)
        return v_add(rotated, self.enu_position)

    def geodetic_to_enu(self, lat_deg: float, lon_deg: float, altitude_m: float) -> Vec3:
        """WGS84 position → ENU relative to this transformer's ENU origin."""
        ecef = wgs84_to_ecef(lat_deg, lon_deg, altitude_m)
        return _ecef_delta_to_enu(v_sub(ecef, self._origin_ecef),
                                  self._origin_lat, self._origin_lon)

    def enu_to_geodetic(self, east: float, north: float, up: float) -> tuple[float, float, float]:
        """ENU position (meters) → WGS84 lat/lon degrees and altitude meters."""
        delta = _enu_to_ecef_delta((east, north, up), self._origin_lat, self._origin_lon)
        return ecef_to_geodetic(self._origin_ecef[0] + delta[0],
                                self._origin_ecef[1] + delta[1],
                                self._origin_ecef[2] + delta[2])
