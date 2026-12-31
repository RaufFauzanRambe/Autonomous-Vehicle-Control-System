"""LiDAR ingestion: MQTT → envelope verification → Kafka ``avcs.raw.lidar``.

Subscribes ``avcs/vehicle/{vehicle_id}/sensor/lidar`` (QoS 1), verifies the
envelope (SHA-256 checksum + sequence continuity), decodes point-cloud scans
(``scan_id``, ``points`` as {x,y,z,intensity}, ``num_points``, ring/FOV
metadata; per-point validation lives in the JSON Schema layer), splits large
scans into chunks so no Kafka record exceeds 1 MiB and publishes through an
injectable transport (default: in-memory no-op stub); ``paho.mqtt`` is
imported lazily and helpers come from :mod:`...ingestion_logger`."""

from __future__ import annotations

import json
from typing import Any, Mapping

from data_pipeline.ingestion.ingestion_logger import (InMemoryTransport, MetricsRegistry,
    Transport, build_envelope, canonical_payload_json, get_context_logger, verify_envelope)

SENSOR_TYPE = "lidar"
KAFKA_TOPIC = "avcs.raw.lidar"
MQTT_TOPIC_TEMPLATE = "avcs/vehicle/{vehicle_id}/sensor/{sensor_type}"
MQTT_QOS = 1                     # mqtt.qos (cloud_config.yaml)
MAX_PAYLOAD_BYTES = 1_048_576    # mqtt.max_payload_bytes
CHUNK_POINTS = 8192               # ~64 B/point ⇒ each chunk record stays under 1 MiB
PAYLOAD_FIELDS = ("scan_id", "points", "num_points", "rings",
                  "horizontal_fov_deg", "vertical_fov_deg", "point_format")
POINT_FIELDS = ("x", "y", "z", "intensity")


class LidarIngestionService:
    """Consume LiDAR scans from MQTT, verify, decode, chunk and publish."""

    def __init__(self, vehicle_id: str = "veh-a1b2", sensor_id: str = "lidar-01",
                 transport: Transport | None = None,
                 metrics: MetricsRegistry | None = None) -> None:
        self.vehicle_id = vehicle_id
        self.sensor_id = sensor_id
        self._transport: Transport = transport if transport is not None else InMemoryTransport()
        self.metrics = metrics if metrics is not None else MetricsRegistry()
        self._log = get_context_logger("data_pipeline.ingestion.lidar_ingestion",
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
        """Subscribe to the lidar MQTT topic; paho is imported lazily."""
        if not host:
            self._log.info("running offline: no MQTT broker configured")
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-untyped]
        except ImportError:
            self._log.warning("paho-mqtt not installed; lidar MQTT subscription disabled")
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
        self.metrics.increment("lidar.received")
        envelope = dict(raw) if isinstance(raw, Mapping) else self._parse_json(raw)
        if envelope is None:
            self.metrics.increment("lidar.parse_failures")
            self._log.warning("message is not a JSON object envelope")
            return False
        errors = verify_envelope(envelope)
        if errors or not self._track_sequence(envelope):
            self.metrics.increment("lidar.envelope_failures")
            self._log.warning("rejected %s: %s", envelope.get("message_id"),
                              "; ".join(errors) or "sequence discontinuity")
            return False
        _decoded, decode_errors = self._decode_payload(envelope["payload"])
        if decode_errors:
            self.metrics.increment("lidar.payload_errors")
            self._log.warning("payload rejected (%s): %s", envelope.get("message_id"),
                              "; ".join(decode_errors))
            return False
        self._publish(envelope)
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
            self.metrics.increment("lidar.duplicates")
            return False
        if seq > prev + 1:
            self.metrics.increment("lidar.sequence_gaps")
            self._log.warning("sequence gap on %s: %d → %d", key, prev, seq)
        return True

    def _decode_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Structurally check and normalize one LiDAR scan payload."""
        errors = [f"payload missing {f}" for f in PAYLOAD_FIELDS if f not in payload]
        points = payload.get("points")
        if not isinstance(points, list) or not points:
            errors.append("points must be a non-empty array")
            points = []
        if payload.get("num_points") != len(points):
            errors.append(f"num_points {payload.get('num_points')!r} != len(points) {len(points)}")
        if not all(isinstance(p, Mapping) and all(f in p for f in POINT_FIELDS)
                   for p in points):
            errors.append(f"a point is missing {POINT_FIELDS} fields")
        bounds = {"rings": (1, 128), "horizontal_fov_deg": (0.0, 360.0),
                  "vertical_fov_deg": (0.0, 180.0)}
        for field, (low, high) in bounds.items():
            value = payload.get(field)
            if not (isinstance(value, (int, float)) and low <= value <= high):
                errors.append(f"{field} out of range [{low}, {high}]")
        if errors:
            return {}, errors
        return {"scan_id": payload["scan_id"], "num_points": len(points),
                "rings": payload["rings"], "horizontal_fov_deg": payload["horizontal_fov_deg"],
                "vertical_fov_deg": payload["vertical_fov_deg"],
                "point_format": payload["point_format"]}, []

    def _publish(self, envelope: Mapping[str, Any]) -> None:
        """Publish the record, chunking large scans so no record exceeds 1 MiB."""
        if len(canonical_payload_json(envelope).encode("utf-8")) <= MAX_PAYLOAD_BYTES:
            self._transport.publish(KAFKA_TOPIC, dict(envelope))
            self.metrics.increment("lidar.records_published")
            return
        payload = envelope["payload"]
        points = payload["points"]
        chunks = [points[i:i + CHUNK_POINTS] for i in range(0, len(points), CHUNK_POINTS)]
        seq, ts = int(envelope["sequence_number"]), int(envelope["timestamp_ms"])
        for index, chunk in enumerate(chunks):
            chunk_payload = {"scan_id": payload["scan_id"], "chunk_index": index,
                            "chunk_total": len(chunks), "num_points": len(chunk), "points": chunk}
            record = build_envelope(envelope["vehicle_id"], envelope["sensor_id"], SENSOR_TYPE,
                                    seq, chunk_payload,
                                    message_id=f"{envelope['message_id']}-c{index:04d}",
                                    timestamp_ms=ts)
            self._transport.publish(KAFKA_TOPIC, record)
        self.metrics.increment("lidar.chunked_scans")
        self._log.info("scan %s split into %d chunks", payload["scan_id"], len(chunks))

    def status(self) -> dict[str, Any]:
        """Health + metrics snapshot consumed by the ingestion manager."""
        snap = self.metrics.snapshot()
        return {"service": "lidar", "sensor_id": self.sensor_id, "running": self._running,
                "mqtt_connected": self._mqtt_client is not None, "mqtt_topic": self.mqtt_topic,
                "kafka_topic": KAFKA_TOPIC,
                "metrics": {k: v for k, v in {**snap["counters"], **snap["gauges"]}.items()
                            if k.startswith("lidar.")}}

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
        self._log.info("lidar ingestion stopped")
