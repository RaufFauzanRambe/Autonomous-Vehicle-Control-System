"""Fleet DTOs for the vehicle and sensor API surfaces.

Field names intentionally mirror :mod:`api.models.vehicle_model` and
:mod:`api.models.sensor_model` so ``VehicleOut(**vehicle.model_dump())``
converts losslessly. Sensor creation/update DTOs live here because the
sensor endpoints share the fleet schema surface.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, computed_field

from api.models.sensor_model import SensorStatus, SensorType
from api.models.vehicle_model import VehicleStatus, VehicleType
from api.schemas.request_schema import SENSOR_ID_PATTERN, VehicleIdStr
from api.schemas.response_schema import iso_utc_from_ms


class VehicleCreate(BaseModel):
    """Request body for POST /api/v1/vehicles."""

    vehicle_id: VehicleIdStr
    name: str = Field(min_length=1, max_length=64, description="Operator-facing display name.", examples=["Aurora Sprint 04"])
    vehicle_type: VehicleType = Field(description="Vehicle category.", examples=["sedan"])


class VehicleUpdate(BaseModel):
    """Request body for PATCH /api/v1/vehicles/{vehicle_id}; all optional."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=64, description="New display name.")
    status: Optional[VehicleStatus] = Field(default=None, description="New fleet status.")


class SensorCreate(BaseModel):
    """Request body for POST /api/v1/sensors (attach a sensor to a vehicle)."""

    sensor_id: str = Field(pattern=SENSOR_ID_PATTERN, description="e.g. 'cam-04'.")
    vehicle_id: VehicleIdStr
    sensor_type: SensorType = Field(description="Sensor family.", examples=["camera"])
    frequency_hz: float = Field(default=10.0, gt=0.0, le=500.0, description="Native sampling rate in hertz.")
    status: SensorStatus = Field(default=SensorStatus.online, description="Initial operational state.")


class SensorStatusUpdate(BaseModel):
    """Request body for PATCH /api/v1/sensors/{sensor_id}/status."""

    status: SensorStatus = Field(description="New operational state.", examples=["offline"])


class LocationOut(BaseModel):
    """Latest known location of a vehicle (mirrors models.vehicle_model.Location)."""

    lat: float = Field(description="Latitude in decimal degrees.")
    lon: float = Field(description="Longitude in decimal degrees.")
    heading_deg: float = Field(description="Heading, clockwise from true north.")
    speed_mps: float = Field(description="Ground speed in meters per second.")
    updated_at_ms: int = Field(description="Position fix time, epoch milliseconds.")

    @computed_field(description="Position fix time as ISO-8601 UTC.")
    @property
    def updated_at_iso(self) -> str:
        return iso_utc_from_ms(self.updated_at_ms)


class SensorOutRef(BaseModel):
    """Sensor view used both nested in VehicleOut and standalone in /sensors."""

    sensor_id: str = Field(description="e.g. 'cam-01'.")
    vehicle_id: str = Field(description="Owning vehicle id.")
    sensor_type: SensorType = Field(description="Sensor family.")
    status: SensorStatus = Field(description="Operational state.")
    frequency_hz: float = Field(description="Native sampling rate in hertz.")
    last_reading_at_ms: Optional[int] = Field(default=None, description="Last sample time, epoch ms.")

    @computed_field(description="Last sample time as ISO-8601 UTC, when known.")
    @property
    def last_reading_at_iso(self) -> Optional[str]:
        if self.last_reading_at_ms is None:
            return None
        return iso_utc_from_ms(self.last_reading_at_ms)


class VehicleOut(BaseModel):
    """Vehicle representation in API responses (mirrors models.vehicle_model.Vehicle)."""

    vehicle_id: str = Field(description="e.g. 'veh-a1b2'.")
    name: str = Field(description="Operator-facing display name.")
    vehicle_type: VehicleType = Field(description="Vehicle category.")
    status: VehicleStatus = Field(description="Fleet status.")
    location: Optional[LocationOut] = Field(default=None, description="Latest known location, if any.")
    sensors: list[SensorOutRef] = Field(default_factory=list, description="Sensors mounted on this vehicle.")


class VehicleDeletedOut(BaseModel):
    """Acknowledgement body for DELETE /api/v1/vehicles/{vehicle_id}."""

    vehicle_id: str = Field(description="Deregistered vehicle id.")
    deleted: bool = Field(default=True, description="Always true on success.")
