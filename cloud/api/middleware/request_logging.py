"""Request logging middleware: request-id correlation plus access lines.

Every request gets an ``X-Request-Id`` (honoring an inbound value so callers
can correlate their own traces), which is stored on ``request.state`` for the
error handlers, echoed back on the response, and logged together with method,
path, status, and duration.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

_LOGGER = logging.getLogger("avcs.api.access")

#: Header used for request correlation.
REQUEST_ID_HEADER = "X-Request-Id"


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Assigns/propagates X-Request-Id and emits one access-log line per request."""

    def __init__(self, app: ASGIApp, logger: logging.Logger | None = None) -> None:
        super().__init__(app)
        self._logger = logger if logger is not None else _LOGGER

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started) * 1000.0
            # The generic 500 handler logs the traceback; this line keeps the
            # access log complete for failing requests too.
            self._logger.error(
                "%s %s -> 500 in %.1fms request_id=%s",
                request.method,
                request.url.path,
                duration_ms,
                request_id,
            )
            raise

        duration_ms = (time.perf_counter() - started) * 1000.0
        self._logger.info(
            "%s %s -> %s in %.1fms request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
