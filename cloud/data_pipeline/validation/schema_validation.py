"""JSON Schema validation of wire envelopes and sensor payloads.

Loads the draft 2020-12 schemas from ``data_pipeline/schemas/`` (path
resolved relative to this file) and validates:

* the full message envelope (required fields and types, inline schema), and
* the ``payload`` object against the per-sensor schema selected by
  ``sensor_type`` (camera / lidar / radar / gps / vehicle_state).

``jsonschema`` is imported at module top level — it is an installed
dependency of the validation tier — but a tiny structural fallback walker
(:meth:`SchemaValidator._fallback`) keeps validation functional, with
reduced precision, should the library ever be unavailable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

try:
    from jsonschema import Draft202012Validator
    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover - jsonschema is installed for this tier
    Draft202012Validator = None  # type: ignore[assignment]
    _HAS_JSONSCHEMA = False

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"
SCHEMA_FILES = {"camera": "camera_schema.json", "lidar": "lidar_schema.json",
                "radar": "radar_schema.json", "gps": "gps_schema.json",
                "vehicle_state": "vehicle_state_schema.json"}
ENVELOPE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["message_id", "vehicle_id", "sensor_id", "sensor_type", "timestamp_ms",
                 "sequence_number", "schema_version", "payload", "checksum"],
    "properties": {
        "message_id": {"type": "string", "pattern": r"^[0-9a-f-]{36}$"},
        "vehicle_id": {"type": "string", "pattern": r"^veh-[0-9a-z]{2,8}$"},
        "sensor_id": {"type": "string", "minLength": 4},
        "sensor_type": {"type": "string"},
        "timestamp_ms": {"type": "integer", "minimum": 0},
        "sequence_number": {"type": "integer", "minimum": 0},
        "schema_version": {"type": "string", "const": "1.0"},
        "payload": {"type": "object"},
        "checksum": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
    },
}


@dataclass(frozen=True)
class ValidationIssue:
    """One validation failure: JSON path, machine code, human message."""

    path: str
    code: str
    message: str

    def as_dict(self) -> dict[str, str]:
        """JSON-serializable view (for deadletter routing / logging)."""
        return {"path": self.path, "code": self.code, "message": self.message}


class SchemaValidator:
    """Validate envelopes and payloads against the draft 2020-12 schemas."""

    def __init__(self, schema_dir: Path = SCHEMA_DIR) -> None:
        self._schemas: dict[str, dict[str, Any]] = {}
        self._validators: dict[str, Any] = {}
        for sensor_type, filename in SCHEMA_FILES.items():
            path = schema_dir / filename
            if not path.is_file():
                continue
            schema = json.loads(path.read_text(encoding="utf-8"))
            self._schemas[sensor_type] = schema
            if _HAS_JSONSCHEMA:
                Draft202012Validator.check_schema(schema)  # fail fast on a broken schema
                self._validators[sensor_type] = Draft202012Validator(schema)
        self._envelope_validator = (Draft202012Validator(ENVELOPE_SCHEMA)
                                    if _HAS_JSONSCHEMA else None)

    @property
    def available_schemas(self) -> tuple[str, ...]:
        """Sensor types whose schema files were found and loaded."""
        return tuple(sorted(self._schemas))

    def validate(self, message: Mapping[str, Any]) -> list[ValidationIssue]:
        """Validate a full wire message: envelope first, then payload schema."""
        issues = self.validate_envelope(message)
        sensor_type = message.get("sensor_type")
        if sensor_type not in SCHEMA_FILES:
            return issues + [ValidationIssue(
                "/sensor_type", "unknown_sensor_type", f"no schema for {sensor_type!r}")]
        payload = message.get("payload")
        if isinstance(payload, Mapping):
            issues.extend(self.validate_payload(str(sensor_type), payload))
        return issues

    def validate_envelope(self, message: Mapping[str, Any]) -> list[ValidationIssue]:
        """Validate the envelope structure (inline schema)."""
        if self._envelope_validator is not None:
            return [ValidationIssue("$", "envelope_schema", error.message)
                    for error in self._envelope_validator.iter_errors(message)]
        return self._fallback(ENVELOPE_SCHEMA, message, "envelope_schema", "$")

    def validate_payload(self, sensor_type: str, payload: Mapping[str, Any]) -> list[ValidationIssue]:
        """Validate a payload against its sensor-type schema."""
        if sensor_type not in self._schemas:
            return [ValidationIssue("$", "schema_unavailable",
                                    f"no schema loaded for sensor type {sensor_type!r}")]
        validator = self._validators.get(sensor_type)
        if validator is not None:
            return [ValidationIssue(error.json_path, "payload_schema", error.message)
                    for error in validator.iter_errors(payload)]
        return self._fallback(self._schemas[sensor_type], payload, "payload_schema", "$")

    def _fallback(self, schema: Mapping[str, Any], instance: Any, code: str,
                  path: str) -> list[ValidationIssue]:
        """Minimal structural checks: type, required, enum, bounds, nesting."""
        issues: list[ValidationIssue] = []
        expected = schema.get("type")
        if expected is not None and not _matches_type(instance, str(expected)):
            issues.append(ValidationIssue(path, code, f"expected type {expected}"))
        if "enum" in schema and instance not in schema["enum"]:
            issues.append(ValidationIssue(path, code, f"not in enum {schema['enum']}"))
        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in schema and instance < schema["minimum"]:
                issues.append(ValidationIssue(path, code, f"below minimum {schema['minimum']}"))
            if "maximum" in schema and instance > schema["maximum"]:
                issues.append(ValidationIssue(path, code, f"above maximum {schema['maximum']}"))
        if isinstance(instance, dict):
            for required in schema.get("required", []):
                if required not in instance:
                    issues.append(ValidationIssue(path, code, f"missing {required}"))
            for key, sub_schema in schema.get("properties", {}).items():
                if key in instance:
                    issues.extend(self._fallback(sub_schema, instance[key], code,
                                                  f"{path}.{key}"))
        if isinstance(instance, list) and "items" in schema:
            for index, item in enumerate(instance):
                issues.extend(self._fallback(schema["items"], item, code, f"{path}[{index}]"))
        return issues


def _matches_type(instance: Any, expected: str) -> bool:
    """JSON Schema type name → Python isinstance check (bool is not integer)."""
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "null":
        return instance is None
    return True


_CHECKSUM_RE = re.compile(r"^[0-9a-f]{64}$")  # documented format of envelope.checksum


def is_checksum_string(value: Any) -> bool:
    """True when ``value`` is a lowercase 64-hex SHA-256 string."""
    return isinstance(value, str) and bool(_CHECKSUM_RE.match(value))
