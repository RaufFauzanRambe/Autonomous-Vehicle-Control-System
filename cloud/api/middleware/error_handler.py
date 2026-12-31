"""Central exception handlers producing the uniform API error envelope.

Also defines the two domain exceptions routes raise for control flow:
:class:`NotFoundError` (HTTP 404) and :class:`ConflictError` (HTTP 409).
Validation failures (FastAPI ``RequestValidationError`` or a raw pydantic
``ValidationError`` raised from route code) map to 422; anything unhandled
maps to a sanitized 500 that never leaks internals.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.schemas.response_schema import error_payload

_LOGGER = logging.getLogger("avcs.api.errors")

# Cap per-field error details so responses stay readable.
_MAX_DETAIL_CHARS = 200


class NotFoundError(Exception):
    """Raised by routes when a referenced entity does not exist (HTTP 404)."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ConflictError(Exception):
    """Raised by routes on uniqueness/state conflicts (HTTP 409)."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


def _request_id(request: Request) -> str | None:
    """Correlation id assigned by the request-logging middleware, if any."""
    return getattr(request.state, "request_id", None)


def _json_safe_errors(errors: list[Any]) -> list[dict[str, Any]]:
    """Reduce pydantic error dicts to JSON-safe entries (drop 'ctx' objects)."""
    safe: list[dict[str, Any]] = []
    for error in errors:
        if isinstance(error, dict):
            safe.append(
                {
                    "loc": [str(part) for part in error.get("loc", ())],
                    "msg": str(error.get("msg", "")),
                    "type": str(error.get("type", "")),
                    "input": repr(error.get("input"))[:_MAX_DETAIL_CHARS],
                }
            )
        else:
            safe.append({"msg": str(error)})
    return safe


async def _request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 envelope for request validation failures."""
    return JSONResponse(
        status_code=422,
        content=error_payload(
            code="validation_error",
            message="request validation failed",
            details=_json_safe_errors(list(exc.errors())),
            request_id=_request_id(request),
        ),
    )


async def _pydantic_validation_handler(request: Request, exc: ValidationError) -> JSONResponse:
    """422 envelope for pydantic validation errors raised inside route code."""
    return JSONResponse(
        status_code=422,
        content=error_payload(
            code="validation_error",
            message="payload validation failed",
            details=_json_safe_errors(exc.errors()),
            request_id=_request_id(request),
        ),
    )


async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Envelope for stray HTTPExceptions (e.g. 401 from a route dependency)."""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload(
            code=f"http_{exc.status_code}",
            message=str(exc.detail),
            request_id=_request_id(request),
        ),
        headers=getattr(exc, "headers", None),
    )


async def _not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
    """404 envelope for missing entities."""
    return JSONResponse(
        status_code=404,
        content=error_payload("not_found", exc.message, details=exc.details, request_id=_request_id(request)),
    )


async def _conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
    """409 envelope for uniqueness/state conflicts."""
    return JSONResponse(
        status_code=409,
        content=error_payload("conflict", exc.message, details=exc.details, request_id=_request_id(request)),
    )


async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Sanitized 500 envelope for unhandled exceptions (details only in logs)."""
    _LOGGER.exception("unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=error_payload(
            code="internal_error",
            message="internal server error",
            request_id=_request_id(request),
        ),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach every error-envelope handler to the application."""
    app.add_exception_handler(RequestValidationError, _request_validation_handler)
    app.add_exception_handler(ValidationError, _pydantic_validation_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(NotFoundError, _not_found_handler)
    app.add_exception_handler(ConflictError, _conflict_handler)
    app.add_exception_handler(Exception, _unhandled_exception_handler)
