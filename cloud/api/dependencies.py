"""Shared FastAPI providers, application singletons, and query dependencies.

The stores and prediction engine live as module-level singletons created
either by the application lifespan (:func:`initialize_stores`) or lazily by
the provider functions below — never at import time.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any, Callable, TypeVar

from fastapi import Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.config import Settings, load_settings
from api.models.prediction_model import PredictionEngine
from api.models.sensor_model import SampleStore, SensorRegistry
from api.models.telemetry_model import TelemetryStore
from api.models.vehicle_model import FleetStore
from api.schemas.request_schema import PaginationParams, TimeRange

_LOGGER = logging.getLogger("avcs.api.stores")

# Singleton instances keyed by name; created by initialize_stores() or lazily.
_SINGLETONS: dict[str, Any] = {}
_STORES_INITIALIZED = False

T = TypeVar("T")


def _singleton(key: str, factory: Callable[[], T]) -> T:
    """Get-or-create a named singleton (stores, engine, ...)."""
    instance = _SINGLETONS.get(key)
    if instance is None:
        instance = factory()
        _SINGLETONS[key] = instance
        _LOGGER.debug("initialized singleton '%s'", key)
    return instance


def get_settings() -> Settings:
    """Effective process settings (cached; see api.config.load_settings)."""
    return load_settings()


def get_fleet_store() -> FleetStore:
    """In-memory fleet registry provider (singleton)."""
    return _singleton("fleet_store", FleetStore)


def get_sensor_registry() -> SensorRegistry:
    """In-memory sensor registry provider (singleton)."""
    return _singleton("sensor_registry", SensorRegistry)


def get_sample_store() -> SampleStore:
    """In-memory raw sensor sample store provider (singleton)."""
    return _singleton("sample_store", SampleStore)


def get_telemetry_store() -> TelemetryStore:
    """In-memory telemetry store provider (singleton)."""
    return _singleton("telemetry_store", TelemetryStore)


def get_prediction_engine() -> PredictionEngine:
    """Kinematic trajectory prediction engine provider (singleton)."""
    return _singleton("prediction_engine", PredictionEngine)


PrincipalDict = dict[str, str]


async def get_current_principal(request: Request) -> PrincipalDict:
    """The authenticated caller, as attached by APIKeyMiddleware.

    Belt-and-braces guard for business routes: the middleware sets
    ``request.state.principal``; a missing principal (e.g. a mounted router
    without the middleware) yields a 401 error envelope.
    """
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, dict) or not principal:
        raise StarletteHTTPException(status_code=401, detail="not authenticated: missing request principal")
    return principal


async def get_pagination_params(
    page: Annotated[int, Query(ge=1, description="1-based page number.")] = 1,
    page_size: Annotated[int, Query(ge=1, le=500, description="Items per page (1-500).")] = 50,
) -> PaginationParams:
    """Validated pagination parameters for list endpoints."""
    return PaginationParams(page=page, page_size=page_size)


async def get_time_range(
    from_ms: Annotated[int | None, Query(ge=0, description="Inclusive lower bound, epoch ms.")] = None,
    to_ms: Annotated[int | None, Query(ge=1, description="Inclusive upper bound, epoch ms.")] = None,
) -> TimeRange:
    """Validated time range; unset bounds open the window (from=0, to=now)."""
    resolved_from = from_ms if from_ms is not None else 0
    resolved_to = to_ms if to_ms is not None else int(time.time() * 1000)
    try:
        return TimeRange(from_ms=resolved_from, to_ms=resolved_to)
    except ValidationError as exc:
        # Re-raise as RequestValidationError so the shared 422 envelope applies.
        raise RequestValidationError(exc.errors()) from exc


def initialize_stores() -> None:
    """Instantiate every singleton up front (called by the app lifespan)."""
    global _STORES_INITIALIZED
    get_fleet_store()
    get_sensor_registry()
    get_sample_store()
    get_telemetry_store()
    get_prediction_engine()
    _STORES_INITIALIZED = True
    _LOGGER.info(
        "stores initialized: %d vehicles, %d sensors, %d telemetry records",
        _SINGLETONS["fleet_store"].count(),
        _SINGLETONS["sensor_registry"].count(),
        _SINGLETONS["telemetry_store"].count(),
    )


def reset_stores() -> None:
    """Drop all singletons (called on shutdown)."""
    global _STORES_INITIALIZED
    _SINGLETONS.clear()
    _STORES_INITIALIZED = False
    _LOGGER.info("stores released")


def stores_initialized() -> bool:
    """Whether the lifespan has initialized the singletons."""
    return _STORES_INITIALIZED


def store_states() -> dict[str, str]:
    """Per-component state map used by the health endpoints."""
    keys = ("fleet_store", "sensor_registry", "sample_store", "telemetry_store", "prediction_engine")
    return {key: ("up" if key in _SINGLETONS else "down") for key in keys}


PaginationDep = Annotated[PaginationParams, Depends(get_pagination_params)]
TimeRangeDep = Annotated[TimeRange, Depends(get_time_range)]
PrincipalDep = Annotated[PrincipalDict, Depends(get_current_principal)]
