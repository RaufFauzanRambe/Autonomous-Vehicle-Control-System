"""Telemetry endpoints: batch ingestion and per-vehicle queries/stats."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, status

from api.dependencies import (
    get_current_principal,
    get_fleet_store,
    get_pagination_params,
    get_telemetry_store,
    get_time_range,
)
from api.middleware.error_handler import NotFoundError
from api.models.telemetry_model import TelemetryRecord, TelemetryStore
from api.models.vehicle_model import FleetStore
from api.schemas.request_schema import PaginationParams, TimeRange, VEHICLE_ID_PATTERN
from api.schemas.response_schema import ApiResponse, Page, ok, paged
from api.schemas.telemetry_schema import (
    RejectionOut,
    TelemetryBatchIn,
    TelemetryBatchOut,
    TelemetryOut,
    TelemetryStatsOut,
)

router = APIRouter(prefix="/api/v1/telemetry", tags=["telemetry"])


def _telemetry_out(record: TelemetryRecord) -> TelemetryOut:
    """Convert a domain record into its API DTO."""
    return TelemetryOut(**record.model_dump(mode="json"))


async def _require_vehicle(fleet: FleetStore, vehicle_id: str) -> None:
    """404 envelope error when the vehicle is unknown."""
    if fleet.get(vehicle_id) is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' is not registered", details={"vehicle_id": vehicle_id})


VehicleIdPath = Annotated[str, Path(pattern=VEHICLE_ID_PATTERN, description="e.g. 'veh-a1b2'.")]


@router.post("/batch", response_model=ApiResponse[TelemetryBatchOut], status_code=status.HTTP_202_ACCEPTED)
async def ingest_telemetry_batch(
    payload: TelemetryBatchIn,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    store: Annotated[TelemetryStore, Depends(get_telemetry_store)],
    principal: Annotated[dict[str, str], Depends(get_current_principal)],
) -> dict[str, Any]:
    """Ingest a batch (1-1000 records, single vehicle) with per-record verdicts."""
    vehicle_id = payload.records[0].vehicle_id
    reasons: list[RejectionOut] = []

    if fleet.get(vehicle_id) is None:
        reasons = [
            RejectionOut(index=index, message_id=str(record.message_id) if record.message_id else None, reason="unknown vehicle")
            for index, record in enumerate(payload.records)
        ]
        return ok(
            TelemetryBatchOut(vehicle_id=vehicle_id, accepted=0, rejected=len(payload.records), reasons=reasons),
            meta={"principal": principal["sub"]},
        )

    accepted = 0
    seen_in_batch: set[str] = set()
    for index, record in enumerate(payload.records):
        message_id = str(record.message_id) if record.message_id is not None else str(uuid.uuid4())
        reason: str | None = None
        if message_id in seen_in_batch:
            reason = "duplicate message_id within batch"
        elif store.has(vehicle_id, message_id):
            reason = "duplicate message_id already ingested"
        if reason is not None:
            reasons.append(RejectionOut(index=index, message_id=message_id, reason=reason))
            continue
        seen_in_batch.add(message_id)
        data = record.model_dump(exclude={"message_id"})
        data["message_id"] = message_id
        store.append(TelemetryRecord(**data))
        accepted += 1

    return ok(
        TelemetryBatchOut(vehicle_id=vehicle_id, accepted=accepted, rejected=len(payload.records) - accepted, reasons=reasons),
        meta={"principal": principal["sub"], "total": len(payload.records)},
    )


@router.get("", response_model=ApiResponse[Page[TelemetryOut]])
async def query_telemetry(
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    store: Annotated[TelemetryStore, Depends(get_telemetry_store)],
    time_range: Annotated[TimeRange, Depends(get_time_range)],
    pagination: Annotated[PaginationParams, Depends(get_pagination_params)],
    vehicle_id: Annotated[str, Query(pattern=VEHICLE_ID_PATTERN, description="Vehicle whose records to query.")],
) -> dict[str, Any]:
    """Query one vehicle's records by time range, newest-first pagination."""
    await _require_vehicle(fleet, vehicle_id)
    items, total = store.query(
        vehicle_id,
        from_ms=time_range.from_ms,
        to_ms=time_range.to_ms,
        offset=pagination.offset,
        limit=pagination.page_size,
    )
    return paged([_telemetry_out(item) for item in items], pagination.page, pagination.page_size, total)


@router.get("/{vehicle_id}/latest", response_model=ApiResponse[TelemetryOut])
async def get_latest_telemetry(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    store: Annotated[TelemetryStore, Depends(get_telemetry_store)],
) -> dict[str, Any]:
    """Most recent telemetry record of a vehicle."""
    await _require_vehicle(fleet, vehicle_id)
    record = store.latest(vehicle_id)
    if record is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' has no telemetry recorded")
    return ok(_telemetry_out(record))


@router.get("/{vehicle_id}/stats", response_model=ApiResponse[TelemetryStatsOut])
async def get_telemetry_stats(
    vehicle_id: VehicleIdPath,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    store: Annotated[TelemetryStore, Depends(get_telemetry_store)],
) -> dict[str, Any]:
    """Aggregate telemetry statistics for a vehicle."""
    await _require_vehicle(fleet, vehicle_id)
    stats = store.stats(vehicle_id)
    if stats is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' has no telemetry recorded")
    return ok(TelemetryStatsOut(vehicle_id=vehicle_id, **stats))
