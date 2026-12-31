"""Telemetry DTOs for batch ingestion and query endpoints.

Field names mirror :mod:`api.models.telemetry_model` so
``TelemetryOut(**record.model_dump())`` converts losslessly.
"""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, computed_field, model_validator

from api.models.telemetry_model import Gear, Position
from api.schemas.request_schema import VehicleIdStr
from api.schemas.response_schema import iso_utc_from_ms


class TelemetryIn(BaseModel):
    """One telemetry record inside a batch (message_id optional server-side)."""

    message_id: Optional[UUID] = Field(default=None, description="Client-assigned id; generated when omitted.")
    vehicle_id: VehicleIdStr
    timestamp_ms: int = Field(ge=0, description="Sample time, epoch milliseconds.")
    position: Position = Field(description="Position fix at sample time.")
    speed_mps: float = Field(ge=0.0, le=90.0, description="Ground speed in meters per second.")
    heading_deg: float = Field(ge=0.0, le=360.0, description="Heading, clockwise from true north.")
    battery_pct: float = Field(ge=0.0, le=100.0, description="Battery state of charge, percent.")
    gear: Gear = Field(description="Engaged gear.")
    odometer_m: float = Field(default=0.0, ge=0.0, description="Odometer reading in meters.")


class TelemetryBatchIn(BaseModel):
    """Request body for POST /api/v1/telemetry/batch (1-1000 records)."""

    records: list[TelemetryIn] = Field(min_length=1, max_length=1000, description="Records of a single vehicle.")

    @model_validator(mode="after")
    def _validate_vehicle_consistency(self) -> "TelemetryBatchIn":
        """A batch must describe exactly one vehicle (its routing key)."""
        ids = {record.vehicle_id for record in self.records}
        if len(ids) != 1:
            raise ValueError(f"all records in a batch must carry the same vehicle_id (found {sorted(ids)})")
        return self


class RejectionOut(BaseModel):
    """Reason one record of a batch was rejected."""

    index: int = Field(ge=0, description="Zero-based position within the batch.")
    message_id: Optional[str] = Field(default=None, description="Client-assigned id, when provided.")
    reason: str = Field(description="Why the record was rejected.")


class TelemetryBatchOut(BaseModel):
    """Per-batch ingestion verdict."""

    vehicle_id: str = Field(description="Vehicle the batch was routed to.")
    accepted: int = Field(ge=0, description="Records appended to the store.")
    rejected: int = Field(ge=0, description="Records refused (duplicates, unknown vehicle, ...).")
    reasons: list[RejectionOut] = Field(default_factory=list, description="One entry per rejected record.")


class TelemetryOut(BaseModel):
    """Telemetry record in API responses (mirrors models.telemetry_model.TelemetryRecord)."""

    message_id: str = Field(description="Globally unique record id.")
    vehicle_id: str = Field(description="Reporting vehicle id.")
    timestamp_ms: int = Field(description="Sample time, epoch milliseconds.")
    position: Position = Field(description="Position fix at sample time.")
    speed_mps: float = Field(description="Ground speed in meters per second.")
    heading_deg: float = Field(description="Heading, clockwise from true north.")
    battery_pct: float = Field(description="Battery state of charge, percent.")
    gear: Gear = Field(description="Engaged gear.")
    odometer_m: float = Field(description="Odometer reading in meters.")

    @computed_field(description="Sample time as ISO-8601 UTC.")
    @property
    def timestamp_iso(self) -> str:
        return iso_utc_from_ms(self.timestamp_ms)


class TelemetryStatsOut(BaseModel):
    """Aggregate telemetry statistics for one vehicle."""

    vehicle_id: str = Field(description="Vehicle the stats cover.")
    count: int = Field(ge=0, description="Stored records for the vehicle.")
    first_timestamp_ms: int = Field(description="Oldest stored record, epoch ms.")
    last_timestamp_ms: int = Field(description="Newest stored record, epoch ms.")
    time_span_ms: int = Field(ge=0, description="Span between oldest and newest record.")
    mean_rate_hz: float = Field(ge=0.0, description="Mean ingestion rate, records per second.")
    mean_speed_mps: float = Field(ge=0.0, description="Mean stored ground speed.")
    max_speed_mps: float = Field(ge=0.0, description="Maximum stored ground speed.")

    @computed_field(description="Newest record time as ISO-8601 UTC.")
    @property
    def last_timestamp_iso(self) -> str:
        return iso_utc_from_ms(self.last_timestamp_ms)
