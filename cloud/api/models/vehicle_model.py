"""Vehicle domain model and the in-memory fleet store.

The demo fleet (veh-a1b2, veh-c3d4, veh-e5f6) is seeded at construction time
with locations and their standard sensor set, mirroring the sensor registry
seeded in :mod:`api.models.sensor_model`.
"""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from api.models.sensor_model import Sensor, build_demo_sensors
from api.schemas.request_schema import VEHICLE_ID_PATTERN, SortOrder


class VehicleType(str, Enum):
    """Vehicle categories operated by the AVCS fleet."""

    sedan = "sedan"
    shuttle = "shuttle"
    van = "van"
    truck = "truck"


class VehicleStatus(str, Enum):
    """Fleet-operations state of a vehicle."""

    active = "active"
    inactive = "inactive"
    maintenance = "maintenance"


class Location(BaseModel):
    """Latest known position and motion of a vehicle."""

    lat: float = Field(ge=-90.0, le=90.0, description="Latitude in decimal degrees.")
    lon: float = Field(ge=-180.0, le=180.0, description="Longitude in decimal degrees.")
    heading_deg: float = Field(ge=0.0, le=360.0, description="Heading, clockwise from true north.")
    speed_mps: float = Field(ge=0.0, le=90.0, description="Ground speed in meters per second.")
    updated_at_ms: int = Field(ge=0, description="Position fix time, epoch milliseconds.")


class Vehicle(BaseModel):
    """A registered vehicle in the fleet, including its mounted sensors."""

    vehicle_id: str = Field(pattern=VEHICLE_ID_PATTERN, description="e.g. 'veh-a1b2'.")
    name: str = Field(min_length=1, max_length=64, description="Operator-facing display name.")
    vehicle_type: VehicleType = Field(description="Vehicle category.")
    status: VehicleStatus = Field(default=VehicleStatus.active, description="Fleet status.")
    location: Optional[Location] = Field(default=None, description="Latest known location, if any.")
    sensors: list[Sensor] = Field(default_factory=list, description="Sensors mounted on this vehicle.")


# Demo fleet: (id, name, type, status, lat, lon, heading, speed_mps).
_DEMO_FLEET_SPEC: tuple[tuple[str, str, VehicleType, VehicleStatus, float, float, float, float], ...] = (
    ("veh-a1b2", "Aurora Sprint 01", VehicleType.sedan, VehicleStatus.active, 37.7749, -122.4194, 45.0, 12.5),
    ("veh-c3d4", "Aurora Shuttle 02", VehicleType.shuttle, VehicleStatus.active, 37.7801, -122.4101, 180.0, 8.3),
    ("veh-e5f6", "Aurora Cargo 03", VehicleType.van, VehicleStatus.maintenance, 37.3382, -121.8863, 90.0, 0.0),
)


class FleetStore:
    """Thread-safe in-memory registry of vehicles (the demo fleet)."""

    def __init__(self, seed: bool = True) -> None:
        self._lock = threading.Lock()
        self._vehicles: dict[str, Vehicle] = {}
        if seed:
            self._seed_demo_fleet()

    def _seed_demo_fleet(self) -> None:
        now_ms = int(time.time() * 1000)
        for index, (vehicle_id, name, vehicle_type, status, lat, lon, heading, speed) in enumerate(_DEMO_FLEET_SPEC, start=1):
            vehicle = Vehicle(
                vehicle_id=vehicle_id,
                name=name,
                vehicle_type=vehicle_type,
                status=status,
                location=Location(
                    lat=lat,
                    lon=lon,
                    heading_deg=heading,
                    speed_mps=speed,
                    updated_at_ms=now_ms,
                ),
                sensors=build_demo_sensors(vehicle_id, index, now_ms),
            )
            self._vehicles[vehicle_id] = vehicle

    def list(
        self,
        status: Optional[VehicleStatus] = None,
        vehicle_type: Optional[VehicleType] = None,
        offset: int = 0,
        limit: int = 50,
        order: SortOrder = SortOrder.asc,
    ) -> tuple[list[Vehicle], int]:
        """Filter vehicles by status/type; returns (page of items, total)."""
        with self._lock:
            selected = [
                vehicle
                for vehicle in self._vehicles.values()
                if (status is None or vehicle.status == status)
                and (vehicle_type is None or vehicle.vehicle_type == vehicle_type)
            ]
            selected.sort(key=lambda item: item.vehicle_id, reverse=order is SortOrder.desc)
            total = len(selected)
            return [item.model_copy(deep=True) for item in selected[offset : offset + limit]], total

    def get(self, vehicle_id: str) -> Optional[Vehicle]:
        """Return a copy of the vehicle, or None when not registered."""
        with self._lock:
            vehicle = self._vehicles.get(vehicle_id)
            return vehicle.model_copy(deep=True) if vehicle is not None else None

    def create(self, vehicle: Vehicle) -> bool:
        """Register a new vehicle; returns False if the id already exists."""
        with self._lock:
            if vehicle.vehicle_id in self._vehicles:
                return False
            self._vehicles[vehicle.vehicle_id] = vehicle
            return True

    def update(self, vehicle_id: str, name: Optional[str] = None, status: Optional[VehicleStatus] = None) -> Optional[Vehicle]:
        """Patch name and/or status; returns the updated vehicle or None."""
        with self._lock:
            vehicle = self._vehicles.get(vehicle_id)
            if vehicle is None:
                return None
            if name is not None:
                vehicle.name = name
            if status is not None:
                vehicle.status = status
            return vehicle.model_copy(deep=True)

    def delete(self, vehicle_id: str) -> bool:
        """Deregister a vehicle; returns False when it was never registered."""
        with self._lock:
            return self._vehicles.pop(vehicle_id, None) is not None

    def add_sensor(self, vehicle_id: str, sensor: Sensor) -> bool:
        """Attach a sensor to a registered vehicle; False when vehicle unknown."""
        with self._lock:
            vehicle = self._vehicles.get(vehicle_id)
            if vehicle is None:
                return False
            vehicle.sensors.append(sensor.model_copy(deep=True))
            return True

    def count(self) -> int:
        """Number of registered vehicles."""
        with self._lock:
            return len(self._vehicles)
