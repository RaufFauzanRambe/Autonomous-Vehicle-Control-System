"""FastAPI application factory for the AVCS Cloud API.

Run from the ``cloud/`` directory::

    python -m uvicorn api.app:app --host 0.0.0.0 --port 8000

or directly (``python api/app.py``). Auth is enforced on every business
route via X-API-Key or Bearer JWT (see api/middleware/authentication.py);
``/health/*`` and the documentation paths stay public.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.config import Settings, load_settings
from api.dependencies import initialize_stores, reset_stores
from api.middleware.authentication import APIKeyMiddleware
from api.middleware.error_handler import register_exception_handlers
from api.middleware.request_logging import RequestLoggingMiddleware
from api.routes.health_routes import router as health_router
from api.routes.prediction_routes import router as prediction_router
from api.routes.sensor_routes import router as sensor_router
from api.routes.telemetry_routes import router as telemetry_router
from api.routes.vehicle_routes import router as vehicle_router

_LOGGER = logging.getLogger("avcs.api")


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the in-memory stores at startup, release them at shutdown."""
    settings = load_settings()
    app.state.settings = settings
    app.state.started_at_ms = int(time.time() * 1000)
    initialize_stores()
    _LOGGER.info(
        "avcs-cloud api v%s started (environment=%s, port=%s, demo_mode=%s)",
        settings.version,
        settings.environment,
        settings.api_port,
        settings.demo_mode,
    )
    try:
        yield
    finally:
        reset_stores()
        _LOGGER.info("avcs-cloud api shut down; stores released")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application: middleware, handlers, routers, lifespan."""
    settings = settings if settings is not None else load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    )

    app = FastAPI(
        title=settings.display_name,
        version=settings.version,
        description=(
            "Fleet, sensor, telemetry, and trajectory-prediction API for the "
            "AVCS cloud tier. All business endpoints require an X-API-Key or "
            "Bearer JWT credential; /health/* is public. Responses use a "
            '{"status": "ok", "data": ..., "meta": ...} envelope.'
        ),
        lifespan=_lifespan,
    )

    # Middleware stack, outermost first: CORS -> request logging -> auth.
    # CORS sits outside auth so browser preflights are answered without
    # credentials; logging sits outside auth so 401s are logged as well.
    app.add_middleware(APIKeyMiddleware)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )

    register_exception_handlers(app)

    for router in (vehicle_router, sensor_router, telemetry_router, prediction_router, health_router):
        app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    _settings = load_settings()
    uvicorn.run(
        app,
        host=_settings.api_host,
        port=_settings.api_port,
        log_level=_settings.log_level.lower(),
    )
