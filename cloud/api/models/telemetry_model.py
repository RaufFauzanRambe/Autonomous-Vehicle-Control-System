"""Telemetry domain model and the bounded in-memory telemetry store.

Records are kept per vehicle as lists sorted by ``timestamp_ms`` (maintained
with :mod:`bisect`), capped at ``MAX_RECORDS_PER_VEHICLE``, with a message-id
set per vehicle for deduplication during batch ingestion.
"""

from __future__ import annotations

import bisect
import math
import threading
import time
import uuid
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from api.models.sensor_model import DEMO_VEHICLE_IDS
from api.schemas.request_schema import VEHICLE_ID_PATTERN

MessageId = uuid.UUID


class Gear(str, Enum):
    """Transmission gear reported in telemetry."""

    park = "park"
    reverse = "reverse"
    neutral = "neutral"
    drive = "drive"


class Position(BaseModel):
    """Geodetic position (WGS-84 decimal degrees plus altitude)."""

    lat: float = Field(ge=-90.0, le=90.0, description="Latitude in decimal degrees.")
    lon: float = Field(ge=-180.0, le=180.0, description="Longitude in decimal degrees.")
    alt: float = Field(default=0.0, ge=-1000.0, le=15000.0, description="Altitude in meters.")


class TelemetryRecord(BaseModel):
    """One telemetry sample reported by a vehicle."""

    message_id: MessageId = Field(default_factory=uuid.uuid4, description="Globally unique record id.")
    vehicle_id: str = Field(pattern=VEHICLE_ID_PATTERN, description="Reporting vehicle id.")
    timestamp_ms: int = Field(ge=0, description="Sample time, epoch milliseconds.")
    position: Position = Field(description="Position fix at sample time.")
    speed_mps: float = Field(ge=0.0, le=90.0, description="Ground speed in meters per second.")
    heading_deg: float = Field(ge=0.0, le=360.0, description="Heading, clockwise from true north.")
    battery_pct: float = Field(ge=0.0, le=100.0, description="Battery state of charge, percent.")
    gear: Gear = Field(description="Engaged gear.")
    odometer_m: float = Field(default=0.0, ge=0.0, description="Odometer reading in meters.")


# Demo telemetry: (lat, lon, heading, speed, battery, gear, samples).
_DEMO_TELEMETRY_SPEC: tuple[tuple[float, float, float, float, float, Gear, int], ...] = (
    (37.7749, -122.4194, 45.0, 12.5, 88.0, Gear.drive, 5),
    (37.7801, -122.4101, 180.0, 8.3, 76.0, Gear.drive, 5),
    (37.3382, -121.8863, 90.0, 0.0, 92.0, Gear.park, 5),
)

_EARTH_M_PER_DEG_LAT = 111_320.0


class TelemetryStore:
    """Thread-safe, per-vehicle time-ordered telemetry store."""

    MAX_RECORDS_PER_VEHICLE = 5000

    def __init__(self, seed: bool = True) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, list[TelemetryRecord]] = {}
        self._message_ids: dict[str, set[str]] = {}
        if seed:
            self._seed_demo_fleet()

    def _seed_demo_fleet(self) -> None:
        now_ms = int(time.time() * 1000)
        for vehicle_id, (lat, lon, heading, speed, battery, gear, samples) in zip(DEMO_VEHICLE_IDS, _DEMO_TELEMETRY_SPEC):
            heading_rad = math.radians(heading)
            north_mps = speed * math.cos(heading_rad)
            east_mps = speed * math.sin(heading_rad)
            lon_scale = math.cos(math.radians(lat))
            for step in range(samples):
                elapsed_s = (samples - 1 - step) * 5.0
                record = TelemetryRecord(
                    vehicle_id=vehicle_id,
                    timestamp_ms=now_ms - int(elapsed_s * 1000),
                    position=Position(
                        lat=round(lat - north_mps * elapsed_s / _EARTH_M_PER_DEG_LAT, 6),
                        lon=round(lon - east_mps * elapsed_s / (_EARTH_M_PER_DEG_LAT * lon_scale), 6),
                        alt=12.0,
                    ),
                    speed_mps=speed,
                    heading_deg=heading,
                    battery_pct=battery - step,
                    gear=gear,
                    odometer_m=10_000.0 + speed * (samples - step) * 5.0,
                )
                self.append(record)

    def append(self, record: TelemetryRecord) -> None:
        """Insert a record keeping per-vehicle time order and size bounds."""
        with self._lock:
            records = self._records.setdefault(record.vehicle_id, [])
            bisect.insort(records, record, key=lambda item: item.timestamp_ms)
            ids = self._message_ids.setdefault(record.vehicle_id, set())
            ids.add(str(record.message_id))
            overflow = len(records) - self.MAX_RECORDS_PER_VEHICLE
            if overflow > 0:
                for evicted in records[:overflow]:
                    ids.discard(str(evicted.message_id))
                del records[:overflow]

    def has(self, vehicle_id: str, message_id: str) -> bool:
        """Whether a message id was already ingested for the vehicle."""
        with self._lock:
            return message_id in self._message_ids.get(vehicle_id, set())

    def latest(self, vehicle_id: str) -> Optional[TelemetryRecord]:
        """Most recent record for a vehicle, if any."""
        with self._lock:
            records = self._records.get(vehicle_id)
            return records[-1].model_copy(deep=True) if records else None

    def query(
        self,
        vehicle_id: str,
        from_ms: int,
        to_ms: int,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[TelemetryRecord], int]:
        """Records with timestamp in [from_ms, to_ms]; returns (page, total)."""
        with self._lock:
            records = self._records.get(vehicle_id, [])
            low = bisect.bisect_left(records, from_ms, key=lambda item: item.timestamp_ms)
            high = bisect.bisect_right(records, to_ms, key=lambda item: item.timestamp_ms)
            selected = [record.model_copy(deep=True) for record in records[low:high]]
            total = len(selected)
            return selected[offset : offset + limit], total

    def stats(self, vehicle_id: str) -> Optional[dict[str, Any]]:
        """Aggregate statistics over a vehicle's stored records."""
        with self._lock:
            records = self._records.get(vehicle_id, [])
            if not records:
                return None
            span_ms = records[-1].timestamp_ms - records[0].timestamp_ms
            speeds = [record.speed_mps for record in records]
            return {
                "count": len(records),
                "first_timestamp_ms": records[0].timestamp_ms,
                "last_timestamp_ms": records[-1].timestamp_ms,
                "time_span_ms": span_ms,
                "mean_rate_hz": (len(records) / (span_ms / 1000.0)) if span_ms > 0 else float(len(records)),
                "mean_speed_mps": sum(speeds) / len(speeds),
                "max_speed_mps": max(speeds),
            }

    def count(self, vehicle_id: Optional[str] = None) -> int:
        """Stored record count for one vehicle, or across the whole store."""
        with self._lock:
            if vehicle_id is None:
                return sum(len(items) for items in self._records.values())
            return len(self._records.get(vehicle_id, []))
