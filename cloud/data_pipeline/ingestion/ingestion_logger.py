"""Shared runtime facilities for the AVCS ingestion tier.

Structured logging (:func:`get_logger` → JSON lines; :func:`get_context_logger`
→ LoggerAdapter carrying vehicle_id/sensor_id context), metrics
(:class:`MetricsRegistry`: counters, gauges, snapshot) and the wire contract
shared by every ingestion service: envelope constants, SHA-256 checksum
helpers, envelope construction/verification and the injectable transport
layer (``Transport`` protocol, in-memory stub, lazy Kafka builder).

Only the standard library is imported at module load; ``confluent_kafka`` is
imported lazily inside :func:`build_kafka_transport` and paho-mqtt only ever
inside the services' MQTT connect methods, so the whole tier imports cleanly
with neither broker client library installed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Mapping, Protocol

#: Contextual fields the JSON formatter copies onto every record when present.
_CONTEXT_FIELDS = ("vehicle_id", "sensor_id", "sensor_type", "message_id", "sequence_number")

#: Mandatory fields of the wire message envelope (see data_pipeline/README.md).
ENVELOPE_FIELDS = ("message_id", "vehicle_id", "sensor_id", "sensor_type", "timestamp_ms",
                   "sequence_number", "schema_version", "payload", "checksum")
SCHEMA_VERSION = "1.0"


class JsonFormatter(logging.Formatter):
    """Format :class:`logging.LogRecord` objects as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z", "level": record.levelname,
            "logger": record.name, "message": record.getMessage()}
        for field in _CONTEXT_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, separators=(",", ":"), default=str)


class ContextLogger(logging.LoggerAdapter):
    """LoggerAdapter that injects fixed contextual fields into every record."""

    def __init__(self, logger: logging.Logger, context: Mapping[str, Any]) -> None:
        super().__init__(logger, dict(context))

    def process(self, msg: Any, kwargs: Mapping[str, Any]) -> tuple[Any, Mapping[str, Any]]:
        extra = dict(kwargs.get("extra") or {})  # type: ignore[arg-type]
        extra.update(self.extra)
        return msg, {"extra": extra}


def _log_level() -> int:
    """Effective level: ``AVCS_LOG_LEVEL`` override, INFO per cloud_config.yaml."""
    return getattr(logging, os.environ.get("AVCS_LOG_LEVEL", "INFO").upper(), logging.INFO)


def get_logger(name: str) -> logging.Logger:
    """Return a stdlib logger emitting JSON lines to stdout (idempotent)."""

    logger = logging.getLogger(name)
    if not any(getattr(handler, "_avcs_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._avcs_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.setLevel(_log_level())
        logger.propagate = False
    return logger


def get_context_logger(name: str, **context: Any) -> ContextLogger:
    """Return a :class:`ContextLogger` bound to a vehicle/sensor context."""
    return ContextLogger(get_logger(name), context)


class MetricsRegistry:
    """Minimal in-process metrics registry: counters and gauges.

    Counters only ever increase (``increment``); gauges hold the last value
    assigned (``set``).  :meth:`snapshot` returns a JSON-serializable dict
    for the ingestion manager's periodic stats logging.
    """

    def __init__(self) -> None:
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}

    def increment(self, name: str, value: float = 1.0) -> None:
        """Add ``value`` (default 1) to counter ``name``."""
        self._counters[name] = self._counters.get(name, 0.0) + value

    def set(self, name: str, value: float) -> None:
        """Set gauge ``name`` to ``value``."""
        self._gauges[name] = value

    def counter(self, name: str) -> float:
        """Read a counter (0.0 when never incremented)."""
        return self._counters.get(name, 0.0)

    def gauge(self, name: str) -> float:
        """Read a gauge (0.0 when never set)."""
        return self._gauges.get(name, 0.0)

    def snapshot(self) -> dict[str, dict[str, float]]:
        """Return ``{"counters": {...}, "gauges": {...}}`` for logging."""
        return {"counters": dict(sorted(self._counters.items())),
                "gauges": dict(sorted(self._gauges.items()))}


def canonical_payload_json(payload: Mapping[str, Any]) -> str:
    """Canonical JSON form of a payload: sorted keys, no insignificant space."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def compute_checksum(payload: Mapping[str, Any]) -> str:
    """Envelope checksum: SHA-256 hex digest of the canonical payload JSON."""
    return hashlib.sha256(canonical_payload_json(payload).encode("utf-8")).hexdigest()


def verify_envelope(envelope: Mapping[str, Any]) -> list[str]:
    """Structural + checksum verification of a wire envelope; error strings."""
    errors = [f"missing field: {f}" for f in ENVELOPE_FIELDS if f not in envelope]
    if not isinstance(envelope.get("payload"), Mapping):
        return errors + ["payload must be a JSON object"]
    if envelope.get("checksum") != compute_checksum(envelope["payload"]):
        errors.append("checksum mismatch")
    if envelope.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version: {envelope.get('schema_version')!r}")
    return errors


def build_envelope(vehicle_id: str, sensor_id: str, sensor_type: str, sequence_number: int,
                   payload: Mapping[str, Any], *, message_id: str | None = None,
                   timestamp_ms: int | None = None) -> dict[str, Any]:
    """Build a valid wire envelope; ``message_id`` defaults to a deterministic
    uuid5 (real vehicles send random uuid4 values; demos need reproducibility)."""

    return {"message_id": message_id or str(uuid.uuid5(
                uuid.NAMESPACE_URL, f"avcs/{vehicle_id}/{sensor_id}/{sensor_type}/{sequence_number}")),
            "vehicle_id": vehicle_id, "sensor_id": sensor_id, "sensor_type": sensor_type,
            "timestamp_ms": int(timestamp_ms if timestamp_ms is not None else time.time() * 1000),
            "sequence_number": int(sequence_number), "schema_version": SCHEMA_VERSION,
            "payload": dict(payload), "checksum": compute_checksum(payload)}


class Transport(Protocol):
    """Publishing interface every ingestion service is transport-injected with."""

    def publish(self, topic: str, record: Mapping[str, Any]) -> None: ...


class InMemoryTransport:
    """No-op in-memory transport: records are collected, nothing is sent.

    Default when Kafka is unavailable; used by the in-repo demos.
    """

    def __init__(self) -> None:
        self.published: list[tuple[str, dict[str, Any]]] = []

    def publish(self, topic: str, record: Mapping[str, Any]) -> None:
        self.published.append((topic, dict(record)))


def build_kafka_transport(bootstrap_servers: str) -> Transport:
    """Kafka-backed transport, or the in-memory stub when confluent-kafka is
    unavailable (lazy import; a missing library degrades, never crashes)."""

    try:
        from confluent_kafka import Producer  # type: ignore[import-untyped]
    except ImportError:
        get_logger(__name__).warning("confluent-kafka not installed; using in-memory stub")
        return InMemoryTransport()

    class KafkaTransport:
        """Thin synchronous wrapper around a confluent-kafka producer."""

        def __init__(self, producer: Any) -> None:
            self._producer = producer

        def publish(self, topic: str, record: Mapping[str, Any]) -> None:
            self._producer.produce(topic, canonical_payload_json(record).encode("utf-8"))
            self._producer.poll(0)

    return KafkaTransport(Producer({"bootstrap.servers": bootstrap_servers}))
