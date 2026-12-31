"""GPS ingestion: MQTT → envelope verification → Kafka ``avcs.raw.gps``.

Subscribes ``avcs/vehicle/{vehicle_id}/sensor/gps`` (QoS 1), verifies the
wire envelope (SHA-256 checksum + sequence continuity), decodes GPS fixes
(latitude, longitude, altitude, 2d/3d fix type, HDOP, satellite count, speed,
heading) with explicit latitude/longitude range validation (lat ∈ [-90, 90],
lon ∈ [-180, 180]) and publishes through an injectable transport (default:
in-memory no-op stub).  ``paho.mqtt`` is imported lazily; helpers come from
:mod:`...ingestion_logger`.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from data_pipeline.ingestion.ingestion_logger import (InMemoryTransport, MetricsRegistry,
    Transport, build_envelope, get_context_logger, verify_envelope)

SENSOR_TYPE = "gps"
KAFKA_TOPIC = "avcs.raw.gps"
MQTT_TOPIC_TEMPLATE = "avcs/vehicle/{vehicle_id}/sensor/{sensor_type}"
MQTT_QOS = 1                    # mqtt.qos (cloud_config.yaml)
FIX_TYPES = ("2d", "3d")
PAYLOAD_FIELDS = ("latitude", "longitude", "altitude_m", "fix_type", "hdop",
                  "satellites", "speed_mps", "heading_deg")


class GpsIngestionService:
    """Consume GPS fixes from MQTT, verify, decode and publish."""

    def __init__(self, vehicle_id: str = "veh-a1b2", sensor_id: str = "gps-01",
                 transport: Transport | None = None,
                 metrics: MetricsRegistry | None = None) -> None:
        self.vehicle_id = vehicle_id
        self.sensor_id = sensor_id
        self._transport: Transport = transport if transport is not None else InMemoryTransport()
        self.metrics = metrics if metrics is not None else MetricsRegistry()
        self._log = get_context_logger("data_pipeline.ingestion.gps_ingestion",
                                       vehicle_id=vehicle_id, sensor_id=sensor_id)
        self._last_sequence: dict[str, int] = {}
        self._mqtt_client: Any | None = None
        self._running = False

    @property
    def mqtt_topic(self) -> str:
        """MQTT topic this service subscribes to (QoS 1)."""
        return MQTT_TOPIC_TEMPLATE.format(vehicle_id=self.vehicle_id, sensor_type=SENSOR_TYPE)

    def start(self, mqtt_host: str | None = None, mqtt_port: int = 1883,
              username: str | None = None, password: str | None = None,
              tls: bool = False) -> bool:
        """Start the service; with a broker host, subscribe to the MQTT topic."""
        self._running = True
        self._connect_mqtt(mqtt_host, mqtt_port, username, password, tls)
        return self._running

    def _connect_mqtt(self, host: str | None, port: int, username: str | None,
                      password: str | None, tls: bool) -> bool:
        """Subscribe to the GPS MQTT topic; paho is imported lazily."""
        if not host:
            self._log.info("running offline: no MQTT broker configured")
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-untyped]
        except ImportError:
            self._log.warning("paho-mqtt not installed; gps MQTT subscription disabled")
            return False
        try:  # paho-mqtt >= 2.0 requires the callback API version
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"avcs-{self.sensor_id}")
        except AttributeError:
            client = mqtt.Client(client_id=f"avcs-{self.sensor_id}")
        if username:
            client.username_pw_set(username, password)
        if tls:
            client.tls_set()
        client.on_message = lambda _c, _u, message: self.handle_message(message.payload)
        client.connect(host, port, keepalive=60)
        client.loop_start()
        client.subscribe(self.mqtt_topic, qos=MQTT_QOS)
        self._mqtt_client = client
        return True

    def handle_message(self, raw: bytes | str | Mapping[str, Any]) -> bool:
        """Verify, decode and publish one wire message; returns acceptance."""
        self.metrics.increment("gps.received")
        envelope = dict(raw) if isinstance(raw, Mapping) else self._parse_json(raw)
        if envelope is None:
            self.metrics.increment("gps.parse_failures")
            self._log.warning("message is not a JSON object envelope")
            return False
        errors = verify_envelope(envelope)
        if errors or not self._track_sequence(envelope):
            self.metrics.increment("gps.envelope_failures")
            self._log.warning("rejected %s: %s", envelope.get("message_id"),
                              "; ".join(errors) or "sequence discontinuity")
            return False
        _decoded, decode_errors = self._decode_payload(envelope["payload"])
        if decode_errors:
            self.metrics.increment("gps.payload_errors")
            self._log.warning("payload rejected (%s): %s", envelope.get("message_id"),
                              "; ".join(decode_errors))
            return False
        self._transport.publish(KAFKA_TOPIC, dict(envelope))
        self.metrics.increment("gps.records_published")
        return True

    def _parse_json(self, raw: bytes | str) -> dict[str, Any] | None:
        """Parse a raw JSON message into an envelope dict."""
        try:
            parsed: Any = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        return parsed if isinstance(parsed, dict) else None

    def _track_sequence(self, envelope: Mapping[str, Any]) -> bool:
        """Per-sensor sequence continuity: reject duplicates/regressions, warn gaps."""
        seq = envelope.get("sequence_number")
        if not isinstance(seq, int):
            return False
        key = str(envelope.get("sensor_id", self.sensor_id))
        prev = self._last_sequence.get(key)
        self._last_sequence[key] = seq
        if prev is None:
            return True
        if seq <= prev:
            self.metrics.increment("gps.duplicates")
            return False
        if seq > prev + 1:
            self.metrics.increment("gps.sequence_gaps")
            self._log.warning("sequence gap on %s: %d → %d", key, prev, seq)
        return True

    def _decode_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Structurally check and normalize one GPS fix payload."""
        errors = [f"payload missing {f}" for f in PAYLOAD_FIELDS if f not in payload]
        for field, low, high in (("latitude", -90.0, 90.0), ("longitude", -180.0, 180.0),
                                 ("heading_deg", 0.0, 360.0), ("hdop", 0.0, 20.0)):
            value = payload.get(field)
            if not (isinstance(value, (int, float)) and low <= value <= high):
                errors.append(f"{field} out of range [{low}, {high}]")
        if payload.get("fix_type") not in FIX_TYPES:
            errors.append(f"invalid fix_type: {payload.get('fix_type')!r}")
        satellites = payload.get("satellites")
        if not (isinstance(satellites, int) and 0 <= satellites <= 64):
            errors.append("satellites out of range [0, 64]")
        if errors:
            return {}, errors
        return {f: payload[f] for f in PAYLOAD_FIELDS}, []

    def status(self) -> dict[str, Any]:
        """Health + metrics snapshot consumed by the ingestion manager."""
        snap = self.metrics.snapshot()
        return {"service": "gps", "sensor_id": self.sensor_id, "running": self._running,
                "mqtt_connected": self._mqtt_client is not None, "mqtt_topic": self.mqtt_topic,
                "kafka_topic": KAFKA_TOPIC,
                "metrics": {k: v for k, v in {**snap["counters"], **snap["gauges"]}.items()
                            if k.startswith("gps.")}}

    def stop(self) -> None:
        """Graceful stop: unsubscribe, disconnect and stop the MQTT loop."""
        self._running = False
        client, self._mqtt_client = self._mqtt_client, None
        if client is not None:
            try:
                client.unsubscribe(self.mqtt_topic)
                client.disconnect()
                client.loop_stop()
            except Exception as exc:  # pragma: no cover - depends on broker state
                self._log.warning("MQTT teardown issue: %s", exc)
        self._log.info("gps ingestion stopped")
