"""Fleet endpoints: CRUD over vehicles plus location and sensor sub-resources.

Every response uses the shared envelope from
:mod:`api.schemas.response_schema`; unknown ids raise :class:`NotFoundError`
which the error middleware renders as a 404 envelope.
"""

from __future__ import annotations

from typing import Annotated, Any, Optional

from fastapi import APIRouter, Depends, Path, Query, status

from api.dependencies import (
    get_fleet_store,
    get_pagination_params,
    get_sensor_registry,
)
from api.middleware.error_handler import ConflictError, NotFoundError
from api.models.sensor_model import SensorRegistry, SensorStatus, SensorType
from api.models.vehicle_model import FleetStore, Vehicle, VehicleStatus, VehicleType
from api.schemas.request_schema import VEHICLE_ID_PATTERN, PaginationParams, SortOrder
from api.schemas.response_schema import ApiResponse, Page, ok, paged
from api.schemas.vehicle_schema import (
    LocationOut,
    SensorOutRef,
    VehicleCreate,
    VehicleDeletedOut,
    VehicleOut,
    VehicleUpdate,
)

router = APIRouter(prefix="/api/v1/vehicles", tags=["vehicles"])


def _vehicle_out(vehicle: Vehicle) -> VehicleOut:
    """Convert a domain Vehicle into its API DTO."""
    return VehicleOut(**vehicle.model_dump(mode="json"))


async def _require_vehicle(fleet: FleetStore, vehicle_id: str) -> Vehicle:
    """Fetch a vehicle or raise the 404 envelope error."""
    vehicle = fleet.get(vehicle_id)
    if vehicle is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' is not registered", details={"vehicle_id": vehicle_id})
    return vehicle


VehicleIdPath = Annotated[str, Path(pattern=VEHICLE_ID_PATTERN, description="e.g. 'veh-a1b2'.")]


@router.get("", response_model=ApiResponse[Page[VehicleOut]])
async def list_vehicles(
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    pagination: Annotated[PaginationParams, Depends(get_pagination_params)],
    vehicle_status: Annotated[Optional[VehicleStatus], Query(alias="status", description="Filter by fleet status.")] = None,
    vehicle_type: Annotated[Optional[VehicleType], Query(description="Filter by vehicle category.")] = None,
    sort: Annotated[SortOrder, Query(description="Sort direction by vehicle_id.")] = SortOrder.asc,
) -> dict[str, Any]:
    """List vehicles with optional status/type filters and pagination."""
    items, total = fleet.list(
        status=vehicle_status,
        vehicle_type=vehicle_type,
        offset=pagination.offset,
        limit=pagination.page_size,
        order=sort,
    )
    return paged([_vehicle_out(item) for item in items], pagination.page, pagination.page_size, total)


@router.post("", response_model=ApiResponse[VehicleOut], status_code=status.HTTP_201_CREATED)
async def register_vehicle(
    payload: VehicleCreate,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
) -> dict[str, Any]:
    """Register a new vehicle; the id must not already exist."""
    if fleet.get(payload.vehicle_id) is not None:
        raise ConflictError(
            f"vehicle '{payload.vehicle_id}' is already registered",
            details={"vehicle_id": payload.vehicle_id},
        )
    vehicle = Vehicle(vehicle_id=payload.vehicle_id, name=payload.name, vehicle_type=payload.vehicle_type)
    if not fleet.create(vehicle):
        raise ConflictError(f"vehicle '{payload.vehicle_id}' is already registered")
    return ok(_vehicle_out(fleet.get(payload.vehicle_id) or vehicle), meta={"created": payload.vehicle_id})


@router.get("/{vehicle_id}", response_model=ApiResponse[VehicleOut])
async def get_vehicle(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
) -> dict[str, Any]:
    """Fetch a single vehicle by id."""
    vehicle = await _require_vehicle(fleet, vehicle_id)
    return ok(_vehicle_out(vehicle))


@router.patch("/{vehicle_id}", response_model=ApiResponse[VehicleOut])
async def update_vehicle(
    vehicle_id: VehicleIdPath,
    payload: VehicleUpdate,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
) -> dict[str, Any]:
    """Patch a vehicle's name and/or status."""
    await _require_vehicle(fleet, vehicle_id)
    updated = fleet.update(vehicle_id, name=payload.name, status=payload.status)
    if updated is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' is not registered")
    return ok(_vehicle_out(updated), meta={"vehicle_id": vehicle_id})


@router.delete("/{vehicle_id}", response_model=ApiResponse[VehicleDeletedOut])
async def delete_vehicle(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
) -> dict[str, Any]:
    """Deregister a vehicle (sensors/telemetry of other vehicles stay)."""
    await _require_vehicle(fleet, vehicle_id)
    if not fleet.delete(vehicle_id):
        raise NotFoundError(f"vehicle '{vehicle_id}' is not registered")
    return ok(VehicleDeletedOut(vehicle_id=vehicle_id, deleted=True))


@router.get("/{vehicle_id}/location", response_model=ApiResponse[LocationOut])
async def get_vehicle_location(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
) -> dict[str, Any]:
    """Latest known location of a vehicle."""
    vehicle = await _require_vehicle(fleet, vehicle_id)
    if vehicle.location is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' has not reported a location yet")
    return ok(LocationOut(**vehicle.location.model_dump()))


@router.get("/{vehicle_id}/sensors", response_model=ApiResponse[Page[SensorOutRef]])
async def list_vehicle_sensors(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    registry: Annotated[SensorRegistry, Depends(get_sensor_registry)],
    pagination: Annotated[PaginationParams, Depends(get_pagination_params)],
    sensor_type: Annotated[Optional[SensorType], Query(description="Filter by sensor family.")] = None,
    sensor_status: Annotated[Optional[SensorStatus], Query(alias="status", description="Filter by sensor status.")] = None,
) -> dict[str, Any]:
    """List the sensors mounted on one vehicle."""
    await _require_vehicle(fleet, vehicle_id)
    items, total = registry.list(
        vehicle_id=vehicle_id,
        sensor_type=sensor_type,
        status=sensor_status,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    return paged([SensorOutRef(**item.model_dump(mode="json")) for item in items], pagination.page, pagination.page_size, total)
