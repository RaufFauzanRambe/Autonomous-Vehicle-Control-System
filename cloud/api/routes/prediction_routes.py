"""Trajectory-prediction endpoints backed by the kinematic PredictionEngine."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query

from api.dependencies import (
    get_current_principal,
    get_fleet_store,
    get_prediction_engine,
    get_telemetry_store,
)
from api.middleware.error_handler import NotFoundError
from api.models.prediction_model import PredictionEngine, TrajectoryPrediction, TrajectoryRequest
from api.models.telemetry_model import TelemetryStore
from api.models.vehicle_model import FleetStore
from api.schemas.request_schema import VEHICLE_ID_PATTERN
from api.schemas.response_schema import ApiResponse, ok

router = APIRouter(prefix="/api/v1/predictions", tags=["predictions"])

VehicleIdPath = Annotated[str, Path(pattern=VEHICLE_ID_PATTERN, description="e.g. 'veh-a1b2'.")]


async def _require_vehicle(fleet: FleetStore, vehicle_id: str) -> None:
    """404 envelope error when the vehicle is unknown."""
    if fleet.get(vehicle_id) is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' is not registered", details={"vehicle_id": vehicle_id})


@router.post("/{vehicle_id}/trajectory", response_model=ApiResponse[TrajectoryPrediction])
async def predict_trajectory(
    vehicle_id: VehicleIdPath,
    payload: TrajectoryRequest,
    fleet: Annotated[FleetStore, Depends(get_fleet_store)],
    telemetry: Annotated[TelemetryStore, Depends(get_telemetry_store)],
    engine: Annotated[PredictionEngine, Depends(get_prediction_engine)],
    principal: Annotated[dict[str, str], Depends(get_current_principal)],
) -> dict[str, Any]:
    """Predict a constant-velocity trajectory from the latest telemetry.

    The body selects the horizon (1-60 s) and step (0.5-5 s); points are
    flat-earth kinematic extrapolations with confidence decaying linearly.
    """
    await _require_vehicle(fleet, vehicle_id)
    latest = telemetry.latest(vehicle_id)
    if latest is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' has no telemetry to predict from")
    prediction = engine.predict(latest, payload.horizon_s, payload.step_s)
    return ok(prediction, meta={"requested_by": principal["sub"], "points": len(prediction.points)})


@router.get("/{vehicle_id}/latest", response_model=ApiResponse[TrajectoryPrediction])
async def get_latest_prediction(
    vehicle_id: VehicleIdPath,
    engine: Annotated[PredictionEngine, Depends(get_prediction_engine)],
) -> dict[str, Any]:
    """Most recent prediction stored for a vehicle, if any."""
    prediction = engine.latest(vehicle_id)
    if prediction is None:
        raise NotFoundError(f"vehicle '{vehicle_id}' has no stored predictions")
    return ok(prediction)


@router.get("/{vehicle_id}/history", response_model=ApiResponse[list[TrajectoryPrediction]])
async def get_prediction_history(
    vehicle_id: VehicleIdPath,
    engine: Annotated[PredictionEngine, Depends(get_prediction_engine)],
    limit: Annotated[int, Query(ge=1, le=100, description="Most recent predictions to return.")] = 20,
) -> dict[str, Any]:
    """Recent predictions for a vehicle, newest first."""
    history = engine.history(vehicle_id, limit=limit)
    return ok(history, meta={"count": len(history), "limit": limit})
