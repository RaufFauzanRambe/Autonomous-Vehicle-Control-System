"""Sensor domain model plus the in-memory sensor registry and sample store.

``SensorRegistry`` holds sensor metadata (one entry per physical sensor);
``SampleStore`` holds the raw sample dicts recently appended per sensor. Both
are thread-safe and seeded with the demo fleet's sensor set.
"""

from __future__ import annotations

import bisect
import threading
import time
from enum import Enum
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

from api.schemas.request_schema import SENSOR_ID_PATTERN, VEHICLE_ID_PATTERN

# Demo fleet roster (kept in sync with api/models/vehicle_model.py and
# api/models/telemetry_model.py — the three stores seed the same fleet).
DEMO_VEHICLE_IDS: tuple[str, ...] = ("veh-a1b2", "veh-c3d4", "veh-e5f6")


class SensorType(str, Enum):
    """Sensor families carried by an AVCS vehicle."""

    camera = "camera"
    lidar = "lidar"
    radar = "radar"
    gps = "gps"
    vehicle_state = "vehicle_state"


class SensorStatus(str, Enum):
    """Operational state of a sensor."""

    online = "online"
    offline = "offline"
    fault = "fault"


class Sensor(BaseModel):
    """Metadata record for one physical sensor mounted on a vehicle."""

    sensor_id: str = Field(pattern=SENSOR_ID_PATTERN, description="e.g. 'cam-01'.")
    vehicle_id: str = Field(pattern=VEHICLE_ID_PATTERN, description="Owning vehicle id.")
    sensor_type: SensorType = Field(description="Sensor family.")
    status: SensorStatus = Field(default=SensorStatus.online, description="Operational state.")
    frequency_hz: float = Field(default=10.0, gt=0.0, le=500.0, description="Native sampling rate in hertz.")
    last_reading_at_ms: Optional[int] = Field(default=None, description="Last sample timestamp, epoch ms.")


def build_demo_sensors(vehicle_id: str, index: int, now_ms: int) -> list[Sensor]:
    """Standard camera/lidar/radar/gps set for a demo vehicle; ``index`` (1-based)
    keeps sensor ids unique across the fleet (vehicle 2 gets cam-02, ...)."""
    families: tuple[tuple[str, SensorType, float], ...] = (
        ("cam", SensorType.camera, 30.0),
        ("lidar", SensorType.lidar, 10.0),
        ("radar", SensorType.radar, 20.0),
        ("gps", SensorType.gps, 1.0),
    )
    suffix = f"{index:02d}"
    sensors = [
        Sensor(
            sensor_id=f"{family}-{suffix}",
            vehicle_id=vehicle_id,
            sensor_type=sensor_type,
            status=SensorStatus.online,
            frequency_hz=frequency_hz,
            last_reading_at_ms=now_ms,
        )
        for family, sensor_type, frequency_hz in families
    ]
    return sensors


# Per-sensor-family fake payloads used when seeding the demo sample store.
_DEMO_PAYLOADS: dict[str, dict[str, Any]] = {
    "cam": {"resolution": "1920x1080", "dropped_frames": 0},
    "lidar": {"points": 65536, "scan_rate_hz": 10.0},
    "radar": {"detections": 8, "max_range_m": 220.5},
    "gps": {"satellites": 12, "fix_type": "rtk_float"},
}


class SensorRegistry:
    """Thread-safe in-memory registry of sensor metadata."""

    def __init__(self, seed: bool = True) -> None:
        self._lock = threading.Lock()
        self._sensors: dict[str, Sensor] = {}
        if seed:
            self._seed_demo_fleet()

    def _seed_demo_fleet(self) -> None:
        now_ms = int(time.time() * 1000)
        for index, vehicle_id in enumerate(DEMO_VEHICLE_IDS, start=1):
            for sensor in build_demo_sensors(vehicle_id, index, now_ms):
                self._sensors[sensor.sensor_id] = sensor

    def list(
        self,
        vehicle_id: Optional[str] = None,
        sensor_type: Optional[SensorType] = None,
        status: Optional[SensorStatus] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[Sensor], int]:
        """Filter sensors; returns (page of items, total matching count)."""
        with self._lock:
            selected = [
                sensor
                for sensor in sorted(self._sensors.values(), key=lambda item: item.sensor_id)
                if (vehicle_id is None or sensor.vehicle_id == vehicle_id)
                and (sensor_type is None or sensor.sensor_type == sensor_type)
                and (status is None or sensor.status == status)
            ]
            total = len(selected)
            return selected[offset : offset + limit], total

    def get(self, sensor_id: str) -> Optional[Sensor]:
        """Return a copy of the sensor with ``sensor_id``, if registered."""
        with self._lock:
            sensor = self._sensors.get(sensor_id)
            return sensor.model_copy(deep=True) if sensor is not None else None

    def create(self, sensor: Sensor) -> bool:
        """Register a new sensor; returns False if the id is already taken."""
        with self._lock:
            if sensor.sensor_id in self._sensors:
                return False
            self._sensors[sensor.sensor_id] = sensor
            return True

    def update_status(self, sensor_id: str, status: SensorStatus) -> Optional[Sensor]:
        """Update a sensor's operational state; None when unknown."""
        with self._lock:
            sensor = self._sensors.get(sensor_id)
            if sensor is None:
                return None
            sensor.status = status
            return sensor.model_copy(deep=True)

    def delete(self, sensor_id: str) -> bool:
        """Remove a sensor; returns False when it was never registered."""
        with self._lock:
            return self._sensors.pop(sensor_id, None) is not None

    def count(self) -> int:
        """Total number of registered sensors."""
        with self._lock:
            return len(self._sensors)


class SampleStore:
    """Thread-safe in-memory store of raw sensor samples (loose dicts)."""

    MAX_SAMPLES_PER_SENSOR = 200

    def __init__(self, seed: bool = True) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, list[dict[str, Any]]] = {}
        if seed:
            self._seed_demo_fleet()

    def _seed_demo_fleet(self) -> None:
        now_ms = int(time.time() * 1000)
        for index, vehicle_id in enumerate(DEMO_VEHICLE_IDS, start=1):
            for sensor in build_demo_sensors(vehicle_id, index, now_ms):
                family = sensor.sensor_id.split("-")[0]
                for step in range(3):
                    sample = {
                        "sensor_id": sensor.sensor_id,
                        "vehicle_id": vehicle_id,
                        "sensor_type": sensor.sensor_type.value,
                        "timestamp_ms": now_ms - (3 - step) * 10_000,
                        "payload": dict(_DEMO_PAYLOADS[family]),
                    }
                    self.append(sample)

    def append(self, sample: dict[str, Any]) -> None:
        """Insert a sample dict, keeping each sensor's list time-ordered."""
        with self._lock:
            records = self._samples.setdefault(sample["sensor_id"], [])
            bisect.insort(records, sample, key=lambda item: item["timestamp_ms"])
            overflow = len(records) - self.MAX_SAMPLES_PER_SENSOR
            if overflow > 0:
                del records[:overflow]

    def latest(self, sensor_id: str) -> Optional[dict[str, Any]]:
        """Return the most recent sample for a sensor, if any."""
        with self._lock:
            records = self._samples.get(sensor_id)
            return dict(records[-1]) if records else None

    def window(
        self,
        sensor_id: str,
        from_ms: int,
        to_ms: int,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[dict[str, Any]], int]:
        """Query samples in [from_ms, to_ms]; returns (page, total)."""
        with self._lock:
            records = self._samples.get(sensor_id, [])
            low = bisect.bisect_left(records, from_ms, key=lambda item: item["timestamp_ms"])
            high = bisect.bisect_right(records, to_ms, key=lambda item: item["timestamp_ms"])
            selected = [dict(item) for item in records[low:high]]
            total = len(selected)
            return selected[offset : offset + limit], total

    def count(self, sensor_ids: Optional[Iterable[str]] = None) -> int:
        """Total stored samples (all sensors, or only the given ids)."""
        with self._lock:
            if sensor_ids is None:
                return sum(len(items) for items in self._samples.values())
            return sum(len(self._samples.get(sensor_id, ())) for sensor_id in sensor_ids)
