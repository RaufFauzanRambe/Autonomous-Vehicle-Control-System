"""Timestamp validation: epoch sanity, monotonicity and receive-time skew.

Per-record checks (stateful across a stream):

* **Epoch sanity** — ``timestamp_ms`` must be an integer epoch-milliseconds
  value in the years 2020–2035 (configurable bounds, derived from UTC
  datetimes so the arithmetic cannot drift).
* **Monotonicity** — per sensor, timestamps may reorder by a small
  tolerance (10 ms); a larger step backwards is flagged ``non_monotonic``.
* **Skew** — the difference between the cloud receive time and the sensor
  timestamp must not exceed ``max_timestamp_skew_ms`` (100 ms, mirroring
  ``pipeline.max_timestamp_skew_ms`` in ``cloud_config.yaml``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

MAX_SKEW_MS = 100           # pipeline.max_timestamp_skew_ms (cloud_config.yaml)
REORDER_TOLERANCE_MS = 10   # small reorder allowed between samples
MIN_TS_MS = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
MAX_TS_MS = int(datetime(2035, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class TimestampIssue:
    """One timestamp validation failure."""

    path: str
    code: str
    message: str

    def as_dict(self) -> dict[str, str]:
        """JSON-serializable view (for deadletter routing / logging)."""
        return {"path": self.path, "code": self.code, "message": self.message}


class TimestampValidator:
    """Stateful per-sensor timestamp validation."""

    def __init__(self, max_skew_ms: int = MAX_SKEW_MS,
                 reorder_tolerance_ms: int = REORDER_TOLERANCE_MS) -> None:
        self.max_skew_ms = max_skew_ms
        self.reorder_tolerance_ms = reorder_tolerance_ms
        self._last_timestamp: dict[str, int] = {}

    def validate(self, record: Mapping[str, Any],
                 received_at_ms: int | None = None) -> list[TimestampIssue]:
        """Validate one record's timestamp; state advances per sensor.

        The receive time is taken from ``received_at_ms`` when given, then
        from a ``received_at_ms`` field on the record, else "now".
        """

        issues: list[TimestampIssue] = []
        timestamp = record.get("timestamp_ms")
        sensor_key = f"{record.get('vehicle_id', '')}:{record.get('sensor_id', '')}"
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            return [TimestampIssue("/timestamp_ms", "invalid_timestamp",
                                   "timestamp_ms must be an integer epoch-milliseconds value")]
        if not MIN_TS_MS <= timestamp <= MAX_TS_MS:
            issues.append(TimestampIssue(
                "/timestamp_ms", "epoch_out_of_range",
                f"timestamp {timestamp} outside years 2020–2035 "
                f"[{MIN_TS_MS}, {MAX_TS_MS}]"))
        previous = self._last_timestamp.get(sensor_key)
        if previous is not None and timestamp < previous - self.reorder_tolerance_ms:
            issues.append(TimestampIssue(
                "/timestamp_ms", "non_monotonic",
                f"timestamp {timestamp} < previous {previous} beyond "
                f"tolerance {self.reorder_tolerance_ms} ms on {sensor_key}"))
        if previous is None or timestamp > previous:
            self._last_timestamp[sensor_key] = timestamp
        received = received_at_ms
        if received is None:
            received = record.get("received_at_ms")
        if not isinstance(received, int) or isinstance(received, bool):
            received = int(time.time() * 1000)
        skew_ms = received - timestamp
        if abs(skew_ms) > self.max_skew_ms:
            issues.append(TimestampIssue(
                "/timestamp_ms", "excessive_skew",
                f"receive-time skew {skew_ms} ms exceeds {self.max_skew_ms} ms "
                f"on {sensor_key}"))
        return issues

    def reset(self) -> None:
        """Forget per-sensor monotonicity state (e.g. between batches)."""
        self._last_timestamp.clear()
