"""Sensor fusion: a simplified linear Kalman filter producing vehicle state.

State vector ``[x, y, vx, vy, yaw, yaw_rate]`` (x = ENU east, y = ENU north).
``predict`` propagates a constant-velocity + constant-turn model;
``update_gps`` corrects with a GPS position fix (geodetic → ENU via
:mod:`...coordinate_transform`) and ``update_radar_velocity`` with
radar-derived velocity; ``fuse`` applies one aligned frame and emits a
:class:`VehicleStateEstimate` whose ``to_payload`` matches
``schemas/vehicle_state_schema.json``.  Stdlib only; the innovation
covariance is inverted with guarded Gauss-Jordan elimination — a singular
matrix skips the update instead of crashing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from data_pipeline.processing.coordinate_transform import CoordinateTransformer

DEFAULT_GPS_ACCURACY_M = 2.0
DEFAULT_RADAR_SIGMA_MPS = 0.5
PROCESS_ACCEL_SIGMA, PROCESS_YAW_SIGMA = 0.8, 0.6  # m/s², rad/s² white-noise magnitudes


@dataclass
class VehicleStateEstimate:
    """Fused vehicle state produced by :meth:`SensorFusionPipeline.fuse`."""

    position: tuple[float, float]           # ENU meters (east, north)
    velocity: tuple[float, float]           # m/s (east, north)
    yaw: float                              # radians
    yaw_rate: float                         # rad/s
    covariance_diag: tuple[float, ...]      # diagonal of the state covariance
    timestamp_ms: int
    source_sensors: tuple[str, ...] = ()
    quality_flags: dict[str, bool] = field(default_factory=dict)

    def to_payload(self, enu_origin: tuple[float, float, float] | None = None) -> dict[str, Any]:
        """Serialize to a ``vehicle_state`` wire payload (schema 1.0); speed and
        heading are derived here from the velocity vector."""
        transformer = CoordinateTransformer(enu_origin=enu_origin or (0.0, 0.0, 0.0))
        lat, lon, alt = transformer.enu_to_geodetic(self.position[0], self.position[1], 0.0)
        speed_mps = math.hypot(self.velocity[0], self.velocity[1])
        heading_deg = (math.degrees(math.atan2(self.velocity[0], self.velocity[1])) + 360.0) % 360.0
        half_yaw = self.yaw / 2.0
        return {"position": {"lat": lat, "lon": lon, "alt": alt},
                "velocity": {"speed_mps": speed_mps, "heading_deg": heading_deg,
                             "vx_enu": self.velocity[0], "vy_enu": self.velocity[1]},
                "attitude": {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": math.degrees(self.yaw) % 360.0,
                             "quaternion": [0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)]},
                "angular_rate_dps": {"roll_dps": 0.0, "pitch_dps": 0.0,
                                     "yaw_dps": math.degrees(self.yaw_rate)},
                "covariance_diag": list(self.covariance_diag), "source_sensors": list(self.source_sensors),
                "quality_flags": {"valid": True, **{k: bool(v) for k, v in self.quality_flags.items()}},
                "timestamp_ms": self.timestamp_ms}


def _identity(n: int) -> list[list[float]]:
    """Identity matrix of order ``n``."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _transpose(m: list[list[float]]) -> list[list[float]]:
    """Matrix transpose."""
    return [list(row) for row in zip(*m)]


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix product ``a·b``."""
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def _mat_vec(a: list[list[float]], x: Sequence[float]) -> list[float]:
    """Matrix–vector product ``a·x``."""
    return [sum(row[k] * x[k] for k in range(len(x))) for row in a]


def _mat_add(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix sum ``a + b``."""
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _mat_sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix difference ``a - b``."""
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _inverse(matrix: list[list[float]]) -> list[list[float]] | None:
    """Gauss-Jordan inverse with partial pivoting; ``None`` when singular."""
    n = len(matrix)
    augmented = [row[:] + identity_row for row, identity_row in zip(matrix, _identity(n))]
    for column in range(n):
        pivot_row = max(range(column, n), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot_row][column]) < 1e-12:
            return None
        augmented[column], augmented[pivot_row] = augmented[pivot_row], augmented[column]
        pivot = augmented[column][column]
        augmented[column] = [value / pivot for value in augmented[column]]
        for row_index in range(n):
            if row_index != column and augmented[row_index][column] != 0.0:
                factor = augmented[row_index][column]
                augmented[row_index] = [v - factor * p for v, p
                                        in zip(augmented[row_index], augmented[column])]
    return [row[n:] for row in augmented]


_GPS_H = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
_RADAR_H = [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]


class SensorFusionPipeline:
    """Simplified linear Kalman filter over ``[x, y, vx, vy, yaw, yaw_rate]``."""

    def __init__(self, enu_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 initial_position: tuple[float, float] = (0.0, 0.0),
                 initial_velocity: tuple[float, float] = (0.0, 0.0),
                 initial_yaw: float = 0.0) -> None:
        self._transformer = CoordinateTransformer(enu_origin=enu_origin)
        self._x = [*initial_position, *initial_velocity, initial_yaw, 0.0]
        self._p = _identity(6)
        for i, variance in enumerate((100.0, 100.0, 25.0, 25.0, 1.0, 1.0)):
            self._p[i][i] = variance
        self.last_update_ok = True

    def predict(self, dt_s: float) -> None:
        """Constant-velocity + constant-turn propagation for one step."""
        f = _identity(6)
        f[0][2] = f[1][3] = f[4][5] = dt_s
        self._x = _mat_vec(f, self._x)
        self._p = _mat_add(_mat_mul(_mat_mul(f, self._p), _transpose(f)), self._process_noise(dt_s))

    def _process_noise(self, dt_s: float) -> list[list[float]]:
        """White-noise covariance for acceleration and yaw-rate noise."""
        pos = (0.5 * dt_s ** 2 * PROCESS_ACCEL_SIGMA) ** 2
        vel = (dt_s * PROCESS_ACCEL_SIGMA) ** 2
        yaw = (0.5 * dt_s ** 2 * PROCESS_YAW_SIGMA) ** 2
        rate = (dt_s * PROCESS_YAW_SIGMA) ** 2
        q = _identity(6)
        for i, variance in enumerate((pos, pos, vel, vel, yaw, rate)):
            q[i][i] = variance
        return q

    def update_gps(self, east: float, north: float,
                   accuracy_m: float = DEFAULT_GPS_ACCURACY_M) -> bool:
        """Correct position with a GPS fix (ENU meters)."""
        return self._update([east, north], _GPS_H,
                            [[accuracy_m ** 2, 0.0], [0.0, accuracy_m ** 2]])

    def update_radar_velocity(self, vx: float, vy: float,
                             sigma_mps: float = DEFAULT_RADAR_SIGMA_MPS) -> bool:
        """Correct velocity with radar-derived components (m/s, ENU)."""
        return self._update([vx, vy], _RADAR_H, [[sigma_mps ** 2, 0.0], [0.0, sigma_mps ** 2]])

    def _update(self, z: Sequence[float], h: list[list[float]],
                r: list[list[float]]) -> bool:
        """Generic Kalman correction; singular innovation covariance is skipped."""
        h_t = _transpose(h)
        p_h_t = _mat_mul(self._p, h_t)
        s_inv = _inverse(_mat_add(_mat_mul(h, p_h_t), r))
        if s_inv is None:
            self.last_update_ok = False
            return False
        gain = _mat_mul(p_h_t, s_inv)
        predicted = _mat_vec(h, self._x)
        self._x = [state + sum(gain[si][mi] * (z[mi] - predicted[mi]) for mi in range(len(z)))
                   for si, state in enumerate(self._x)]
        self._p = _mat_mul(_mat_sub(_identity(6), _mat_mul(gain, h)), self._p)
        self._symmetrize()
        self.last_update_ok = True
        return True

    def _symmetrize(self) -> None:
        """Enforce symmetry of the covariance matrix (numerical hygiene)."""
        for i in range(6):
            for j in range(i + 1, 6):
                self._p[i][j] = self._p[j][i] = (self._p[i][j] + self._p[j][i]) / 2.0

    def fuse(self, frame: Mapping[str, Any], dt_s: float, timestamp_ms: int) -> VehicleStateEstimate:
        """Predict, correct with an aligned frame's GPS/radar and return the estimate."""
        self.predict(dt_s)
        sources: list[str] = []
        flags: dict[str, bool] = {}
        gps = frame.get("gps")
        if isinstance(gps, Mapping) and "latitude" in gps and "longitude" in gps:
            east, north, _up = self._transformer.geodetic_to_enu(
                float(gps["latitude"]), float(gps["longitude"]), float(gps.get("altitude_m", 0.0)))
            accuracy = float(gps.get("accuracy_m", DEFAULT_GPS_ACCURACY_M))
            flags["position_updated"] = self.update_gps(east, north, accuracy)
            sources.append(str(gps.get("sensor_id", "gps-01")))
        radar = frame.get("radar")
        if isinstance(radar, Mapping) and radar.get("tracks"):
            vx, vy = self._radar_velocity(radar)
            flags["velocity_updated"] = self.update_radar_velocity(vx, vy)
            sources.append(str(radar.get("sensor_id", "radar-01")))
        return VehicleStateEstimate(position=(self._x[0], self._x[1]), velocity=(self._x[2], self._x[3]),
                                    yaw=self._x[4], yaw_rate=self._x[5],
                                    covariance_diag=tuple(self._p[i][i] for i in range(6)),
                                    timestamp_ms=timestamp_ms, source_sensors=tuple(sources),
                                    quality_flags=flags)

    def _radar_velocity(self, radar: Mapping[str, Any]) -> tuple[float, float]:
        """Project the nearest track's range rate onto its azimuth (ENU simplification)."""
        track = min(radar["tracks"], key=lambda t: t.get("range_m", math.inf))
        azimuth = float(track.get("azimuth_rad", math.radians(float(track.get("azimuth_deg", 0.0)))))
        rate = float(track.get("range_rate_mps", 0.0))
        return rate * math.cos(azimuth), rate * math.sin(azimuth)
