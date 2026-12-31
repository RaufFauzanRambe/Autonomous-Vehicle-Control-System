"""Shared response DTOs: the API envelope, pagination, and error bodies.

Every successful API response is wrapped in the envelope::

    {"status": "ok", "data": <payload>, "meta": {...}}

and every failure in::

    {"status": "error", "error": {"code", "message", "details", "request_id"}}

The :func:`ok`, :func:`paged`, and :func:`error_payload` helpers return
JSON-ready dicts, so they can be returned directly from route handlers and
re-validated against parameterized ``response_model`` annotations.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Generic, Literal, Optional, Sequence, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


def iso_utc_from_ms(timestamp_ms: int) -> str:
    """Format epoch milliseconds as an ISO-8601 UTC string (``...Z``).

    The API carries epoch-millisecond ints on the wire; ISO-8601 UTC strings
    are only rendered where a human-readable datetime is surfaced.
    """
    moment = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ApiResponse(BaseModel, Generic[T]):
    """Envelope for every successful response."""

    status: Literal["ok"] = "ok"
    data: T = Field(description="Response payload; shape depends on the endpoint.")
    meta: Optional[dict[str, Any]] = Field(
        default=None, description="Optional free-form metadata (counts, principal, ...)."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"status": "ok", "data": {"id": "veh-a1b2"}, "meta": {"count": 1}},
            ],
        },
    )


class Page(BaseModel, Generic[T]):
    """One page of a paginated collection."""

    items: list[T] = Field(description="Items on this page.")
    page: int = Field(default=1, ge=1, description="1-based page number.")
    page_size: int = Field(default=50, ge=1, le=500, description="Items per page.")
    total: int = Field(default=0, ge=0, description="Total items matching the query.")
    total_pages: int = Field(default=0, ge=0, description="Total number of pages.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "items": [{"vehicle_id": "veh-a1b2"}],
                    "page": 1,
                    "page_size": 50,
                    "total": 3,
                    "total_pages": 1,
                },
            ],
        },
    )


class ErrorBody(BaseModel):
    """Machine-readable description of a failure."""

    code: str = Field(description="Stable error code, e.g. 'not_found'.")
    message: str = Field(description="Human-readable error message.")
    details: Optional[Any] = Field(default=None, description="Structured context (field errors, ...).")
    request_id: Optional[str] = Field(default=None, description="Correlation id of the failing request.")


class ErrorResponse(BaseModel):
    """Envelope for every error response."""

    status: Literal["error"] = "error"
    error: ErrorBody

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "error",
                    "error": {
                        "code": "not_found",
                        "message": "vehicle 'veh-0000' is not registered",
                        "request_id": "3f2a1b9c",
                    },
                },
            ],
        },
    )


def ok(data: Any, meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Build a JSON-ready success envelope around ``data``."""
    envelope = ApiResponse(status="ok", data=data, meta=meta)
    dumped = envelope.model_dump(mode="json")
    if meta is None:
        dumped.pop("meta", None)
    return dumped


def build_page(items: Sequence[Any], page: int, page_size: int, total: int) -> Page:
    """Construct a validated :class:`Page` from raw items."""
    total_pages = math.ceil(total / page_size) if page_size > 0 and total > 0 else 0
    return Page(items=list(items), page=page, page_size=page_size, total=total, total_pages=total_pages)


def paged(
    items: Sequence[Any],
    page: int,
    page_size: int,
    total: int,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a success envelope around one page of results."""
    if meta is None:
        meta = {"total": total}
    return ok(build_page(items, page, page_size, total), meta=meta)


def error_payload(
    code: str,
    message: str,
    details: Any = None,
    request_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a JSON-ready error envelope body."""
    body = ErrorBody(code=code, message=message, details=details, request_id=request_id)
    return {
        "status": "error",
        "error": {key: value for key, value in body.model_dump(mode="json").items() if value is not None},
    }
