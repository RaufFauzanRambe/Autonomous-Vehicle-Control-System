"""Shared request DTOs and identifier types for the AVCS Cloud API.

These types are reused by route dependencies, domain models, and the
per-domain schema modules so that identifiers, pagination, and time-range
conventions stay identical across the API surface.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Vehicle identifiers: 'veh-' followed by exactly four lowercase hex digits,
# e.g. veh-a1b2 (see cloud_metadata.json fleet conventions).
VEHICLE_ID_PATTERN = r"^veh-[0-9a-f]{4}$"

# Sensor identifiers: '<family>-NN' where family is one of the seeded sensor
# families, e.g. cam-01, lidar-02, gps-03.
SENSOR_ID_PATTERN = r"^(cam|lidar|radar|gps|vs)-[0-9]{2}$"

VehicleIdStr = Annotated[
    str,
    Field(
        pattern=VEHICLE_ID_PATTERN,
        min_length=8,
        max_length=8,
        description="Vehicle identifier: 'veh-' + four hex digits, e.g. 'veh-a1b2'.",
        examples=["veh-a1b2", "veh-c3d4"],
    ),
]

SensorIdStr = Annotated[
    str,
    Field(
        pattern=SENSOR_ID_PATTERN,
        description="Sensor identifier: '<family>-NN', e.g. 'cam-01' or 'gps-02'.",
        examples=["cam-01", "lidar-01"],
    ),
]


class SortOrder(str, Enum):
    """Sort direction accepted by list endpoints."""

    asc = "asc"
    desc = "desc"


class PaginationParams(BaseModel):
    """Standard pagination parameters for list endpoints."""

    page: int = Field(default=1, ge=1, description="1-based page number.")
    page_size: int = Field(default=50, ge=1, le=500, description="Items per page (1-500).")

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"page": 1, "page_size": 50}]},
    )

    @property
    def offset(self) -> int:
        """Zero-based offset of the first item on this page."""
        return (self.page - 1) * self.page_size


class TimeRange(BaseModel):
    """Half-open time range in epoch milliseconds: ``from_ms <= t <= to_ms``."""

    from_ms: int = Field(default=0, ge=0, description="Inclusive lower bound, epoch ms.")
    to_ms: int = Field(
        default=4_102_444_800_000,
        ge=1,
        description="Inclusive upper bound, epoch ms.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"from_ms": 1767196800000, "to_ms": 1767283200000}],
        },
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> "TimeRange":
        """Reject inverted ranges (from_ms must be strictly below to_ms)."""
        if self.from_ms >= self.to_ms:
            raise ValueError("from_ms must be strictly less than to_ms")
        return self
