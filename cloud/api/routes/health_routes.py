"""Health endpoints: liveness, readiness, and service status. No auth required."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.config import load_settings
from api.dependencies import (
    get_fleet_store,
    get_prediction_engine,
    get_sample_store,
    get_sensor_registry,
    get_telemetry_store,
    store_states,
    stores_initialized,
)
from api.schemas.response_schema import error_payload, iso_utc_from_ms, ok

router = APIRouter(prefix="/health", tags=["health"])


def _component_counts() -> dict[str, int]:
    """Row counts used by /health/status (cheap in-memory tallies)."""
    return {
        "vehicles": get_fleet_store().count(),
        "sensors": get_sensor_registry().count(),
        "samples": get_sample_store().count(),
        "telemetry_records": get_telemetry_store().count(),
        "predictions": get_prediction_engine().count(),
    }


@router.get("/live")
async def liveness() -> dict[str, Any]:
    """Liveness probe: 200 whenever the process can serve requests."""
    return ok({"alive": True})


@router.get("/ready", response_model=None)
async def readiness(request: Request) -> dict[str, Any] | JSONResponse:
    """Readiness probe: 200 only when config and all stores are initialized."""
    try:
        load_settings()
        config_ok = True
    except Exception:  # pragma: no cover - settings loader degrades, not raises
        config_ok = False

    components = store_states()
    ready = config_ok and stores_initialized() and all(state == "up" for state in components.values())
    if not ready:
        return JSONResponse(
            status_code=503,
            content=error_payload(
                "not_ready",
                "service dependencies are not initialized",
                details={"config": "loaded" if config_ok else "failed", "components": components},
                request_id=getattr(request.state, "request_id", None),
            ),
        )
    return ok({"ready": True, "components": components})


@router.get("/status")
async def service_status(request: Request) -> dict[str, Any]:
    """Service snapshot: version, uptime, component states, counts, buckets."""
    settings = load_settings()
    started_at_ms = getattr(request.app.state, "started_at_ms", None)
    now_ms = int(time.time() * 1000)
    uptime_s = round((now_ms - started_at_ms) / 1000.0, 1) if started_at_ms else 0.0
    return ok(
        {
            "service": settings.service_name,
            "version": settings.version,
            "environment": settings.environment,
            "demo_mode": settings.demo_mode,
            "uptime_s": uptime_s,
            "components": store_states(),
            "counts": _component_counts(),
            "storage": {"provider": "s3", "buckets": dict(settings.buckets)},
            "generated_at_ms": now_ms,
            "generated_at_iso": iso_utc_from_ms(now_ms),
        }
    )
