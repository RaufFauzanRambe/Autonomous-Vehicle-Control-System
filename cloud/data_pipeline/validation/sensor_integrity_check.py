"""Sensor integrity checking: heartbeats, sequence gaps, checksums, staleness.

Incrementally tracks each vehicle/sensor stream from its wire messages and
raises alarms on:

* **checksum mismatch** — recomputed SHA-256 of the canonical payload JSON
  (the same rule the ingestion tier applied on arrival);
* **sequence gaps / duplicates** — ``sequence_number`` continuity per
  sensor;
* **heartbeat absence** — no message within ``heartbeat_interval_ms`` of
  the report time;
* **staleness** — no message within ``staleness_threshold_ms``.

:meth:`SensorIntegrityChecker.check` runs per message;
:meth:`SensorIntegrityChecker.report` summarizes the state into an
:class:`IntegrityReport` of per-sensor :class:`SensorIntegrity` dataclasses.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

HEARTBEAT_INTERVAL_MS = 2000    # expected inter-message time per sensor
STALENESS_THRESHOLD_MS = 5000  # beyond this the stream is stale


def _compute_checksum(payload: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of the canonical payload JSON (envelope contract)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class SensorIntegrity:
    """Integrity state of one sensor stream."""

    sensor_id: str
    sensor_type: str = ""
    last_sequence: int | None = None
    sequence_gaps: int = 0
    duplicates: int = 0
    checksum_failures: int = 0
    last_seen_ms: int | None = None
    alarms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view of the per-sensor state."""
        return {"sensor_id": self.sensor_id, "sensor_type": self.sensor_type,
                "last_sequence": self.last_sequence, "sequence_gaps": self.sequence_gaps,
                "duplicates": self.duplicates, "checksum_failures": self.checksum_failures,
                "last_seen_ms": self.last_seen_ms, "alarms": list(self.alarms)}


@dataclass
class IntegrityReport:
    """Aggregate integrity report over all tracked sensors."""

    generated_at_ms: int
    sensors: dict[str, SensorIntegrity] = field(default_factory=dict)
    alarms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view of the report."""
        return {"generated_at_ms": self.generated_at_ms,
                "sensors": {key: value.as_dict() for key, value in self.sensors.items()},
                "alarms": list(self.alarms)}


class SensorIntegrityChecker:
    """Incremental per-sensor integrity checks plus aggregate reports."""

    def __init__(self, heartbeat_interval_ms: int = HEARTBEAT_INTERVAL_MS,
                 staleness_threshold_ms: int = STALENESS_THRESHOLD_MS) -> None:
        self.heartbeat_interval_ms = heartbeat_interval_ms
        self.staleness_threshold_ms = staleness_threshold_ms
        self._sensors: dict[str, SensorIntegrity] = {}

    def check(self, message: Mapping[str, Any]) -> list[str]:
        """Update state from one message; returns the alarms it raised."""
        sensor_id = str(message.get("sensor_id", ""))
        sensor = self._sensors.get(sensor_id)
        if sensor is None:
            sensor = SensorIntegrity(sensor_id=sensor_id,
                                     sensor_type=str(message.get("sensor_type", "")))
            self._sensors[sensor_id] = sensor
        sensor.sensor_type = str(message.get("sensor_type", sensor.sensor_type))
        alarms: list[str] = []
        timestamp = message.get("timestamp_ms")
        if isinstance(timestamp, int) and not isinstance(timestamp, bool):
            sensor.last_seen_ms = timestamp
        payload = message.get("payload")
        if isinstance(payload, Mapping):
            expected = _compute_checksum(payload)
            if message.get("checksum") != expected:
                sensor.checksum_failures += 1
                alarms.append(f"checksum_mismatch:{sensor_id}")
        sequence = message.get("sequence_number")
        if isinstance(sequence, int) and not isinstance(sequence, bool):
            if sensor.last_sequence is not None:
                if sequence == sensor.last_sequence:
                    sensor.duplicates += 1
                    alarms.append(f"duplicate_sequence:{sensor_id}")
                elif sequence > sensor.last_sequence + 1:
                    sensor.sequence_gaps += 1
                    alarms.append(f"sequence_gap:{sensor_id}:{sensor.last_sequence}->{sequence}")
            sensor.last_sequence = sequence
        return alarms

    def report(self, now_ms: int | None = None) -> IntegrityReport:
        """Summarize per-sensor integrity, heartbeat presence and staleness."""
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        alarms: list[str] = []
        for sensor_id, sensor in self._sensors.items():
            sensor.alarms.clear()
            if sensor.last_seen_ms is None:
                sensor.alarms.append(f"heartbeat_missing:{sensor_id}")
                alarms.extend(sensor.alarms)
                continue
            age = now - sensor.last_seen_ms
            if age > self.heartbeat_interval_ms:
                sensor.alarms.append(f"heartbeat_missing:{sensor_id}")
                alarms.append(sensor.alarms[-1])
            if age > self.staleness_threshold_ms:
                sensor.alarms.append(f"stale:{sensor_id}:age_ms={age}")
                alarms.append(sensor.alarms[-1])
            if sensor.checksum_failures:
                alarms.append(f"checksum_failures:{sensor_id}={sensor.checksum_failures}")
        return IntegrityReport(generated_at_ms=now, sensors=dict(self._sensors), alarms=alarms)
