"""Sensor endpoints: registry CRUD, status transitions, and sample queries."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, Path, Query, status
from pydantic import BaseModel, Field, computed_field

from api.dependencies import (
    get_fleet_store,
    get_pagination_params,
    get_sample_store,
    get_sensor_registry,
    get_time_range,
)
from api.middleware.error_handler import ConflictError, NotFoundError
from api.models.sensor_model import SampleStore, Sensor, SensorRegistry, SensorStatus, SensorType
from api.models.vehicle_model import FleetStore
from api.schemas.request_schema import SENSOR_ID_PATTERN, PaginationParams, TimeRange
from api.schemas.response_schema import ApiResponse, Page, iso_utc_from_ms, ok, paged
from api.schemas.vehicle_schema import SensorCreate, SensorOutRef, SensorStatusUpdate


class SampleOut(BaseModel):
    """DTO for one raw sensor sample; payloads stay free-form dicts."""

    sensor_id: str = Field(description="Sensor that produced the sample.")
    vehicle_id: str = Field(description="Vehicle the sensor is mounted on.")
    sensor_type: SensorType = Field(description="Sensor family.")
    timestamp_ms: int = Field(description="Sample time, epoch milliseconds.")
    payload: dict[str, Any] = Field(description="Opaque sensor payload.")

    @computed_field(description="Sample time as ISO-8601 UTC.")
    @property
    def timestamp_iso(self) -> str:
        return iso_utc_from_ms(self.timestamp_ms)


router = APIRouter(prefix="/api/v1/sensors", tags=["sensors"])

SensorIdPath = Annotated[str, Path(pattern=SENSOR_ID_PATTERN, description="e.g. 'cam-01'.")]


async def _require_sensor(registry: SensorRegistry, sensor_id: str) -> Sensor:
    """Fetch a sensor or raise the 404 envelope error."""
    sensor = registry.get(sensor_id)
    if sensor is None:
        raise NotFoundError(f"sensor '{sensor_id}' is not registered", details={"sensor_id": sensor_id})
    return sensor


@router.get("", response_model=ApiResponse[Page[SensorOutRef]])
async def list_sensors(
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
    pagination: Annotated[PaginationParams, Depends(get_pagination_params)],
    vehicle_id: Annotated[Optional[str], Query(pattern=r"^veh-[0-9a-f]{4}$", description="Filter by owning vehicle.")] = None,
    sensor_type: Annotated[Optional[SensorType], Query(description="Filter by sensor family.")] = None,
    sensor_status: Annotated[Optional[SensorStatus], Query(alias="status", description="Filter by sensor status.")] = None,
) -> dict[str, Any]:
    """List sensors with optional vehicle/type/status filters."""
    items, total = registry.list(
        vehicle_id=vehicle_id,
        sensor_type=sensor_type,
        status=sensor_status,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    return paged([SensorOutRef(**item.model_dump(mode="json")) for item in items], pagination.page, pagination.page_size, total)


@router.post("", response_model=ApiResponse[SensorOutRef], status_code=status.HTTP_201_CREATED)
async def attach_sensor(
    payload: SensorCreate,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
) -> dict[str, Any]:
    """Attach a new sensor to a vehicle (vehicle must already exist)."""
    if fleet.get(payload.vehicle_id) is None:
        raise NotFoundError(
            f"vehicle '{payload.vehicle_id}' is not registered",
            details={"vehicle_id": payload.vehicle_id},
        )
    sensor = Sensor(
        sensor_id=payload.sensor_id,
        vehicle_id=payload.vehicle_id,
        sensor_type=payload.sensor_type,
        status=payload.status,
        frequency_hz=payload.frequency_hz,
    )
    if not registry.create(sensor):
        raise ConflictError(
            f"sensor '{payload.sensor_id}' is already registered",
            details={"sensor_id": payload.sensor_id},
        )
    fleet.add_sensor(payload.vehicle_id, sensor)
    return ok(SensorOutRef(**sensor.model_dump(mode="json")), meta={"attached_to": payload.vehicle_id})


@router.get("/{sensor_id}", response_model=ApiResponse[SensorOutRef])
async def get_sensor(
    sensor_id: SensorIdPath,
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
) -> dict[str, Any]:
    """Fetch a single sensor by id."""
    sensor = await _require_sensor(registry, sensor_id)
    return ok(SensorOutRef(**sensor.model_dump(mode="json")))


@router.patch("/{sensor_id}/status", response_model=ApiResponse[SensorOutRef])
async def update_sensor_status(
    sensor_id: SensorIdPath,
    payload: SensorStatusUpdate,
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
) -> dict[str, Any]:
    """Change a sensor's operational state (online/offline/fault)."""
    await _require_sensor(registry, sensor_id)
    updated = registry.update_status(sensor_id, payload.status)
    if updated is None:
        raise NotFoundError(f"sensor '{sensor_id}' is not registered")
    return ok(SensorOutRef(**updated.model_dump(mode="json")), meta={"sensor_id": sensor_id})


@router.get("/{sensor_id}/data/latest", response_model=ApiResponse[SampleOut])
async def get_latest_sample(
    sensor_id: SensorIdPath,
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
    samples: Annotated[SampleStore, Depends(get_sample_store)],
) -> dict[str, Any]:
    """Most recent raw sample produced by a sensor."""
    await _require_sensor(registry, sensor_id)
    sample = samples.latest(sensor_id)
    if sample is None:
        raise NotFoundError(f"sensor '{sensor_id}' has not produced any samples yet")
    return ok(SampleOut(**sample))


@router.get("/{sensor_id}/data", response_model=ApiResponse[Page[SampleOut]])
async def get_sensor_data(
    sensor_id: SensorIdPath,
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
    samples: Annotated[SampleStore, Depends(get_sample_store)],
    time_range: Annotated[TimeRange, Depends(get_time_range)],
    pagination: Annotated[PaginationParams, Depends(get_pagination_params)],
) -> dict[str, Any]:
    """Windowed, paginated query over a sensor's raw samples."""
    await _require_sensor(registry, sensor_id)
    items, total = samples.window(
        sensor_id,
        from_ms=time_range.from_ms,
        to_ms=time_range.to_ms,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    return paged([SampleOut(**item) for item in items], pagination.page, pagination.page_size, total)
