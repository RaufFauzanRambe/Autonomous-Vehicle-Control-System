"""Camera ingestion: MQTT → envelope verification → Kafka ``avcs.raw.camera``.

Subscribes ``avcs/vehicle/{vehicle_id}/sensor/camera`` (QoS 1), verifies the
envelope (SHA-256 checksum + sequence continuity), decodes the frame, splits
payloads > 1 MiB (MQTT ``max_payload_bytes``) into chunk records and publishes
through an injectable transport (default: in-memory no-op stub); ``paho.mqtt``
is imported lazily and helpers come from :mod:`...ingestion_logger`."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from data_pipeline.ingestion.ingestion_logger import (InMemoryTransport, MetricsRegistry,
    Transport, build_envelope, canonical_payload_json, get_context_logger, verify_envelope)

SENSOR_TYPE = "camera"
KAFKA_TOPIC = "avcs.raw.camera"
MQTT_TOPIC_TEMPLATE = "avcs/vehicle/{vehicle_id}/sensor/{sensor_type}"
MQTT_QOS = 1                               # mqtt.qos (cloud_config.yaml)
MAX_PAYLOAD_BYTES = 1_048_576              # mqtt.max_payload_bytes
CHUNK_B64_CHARS = MAX_PAYLOAD_BYTES // 2   # keeps each chunk record under 1 MiB
PAYLOAD_FIELDS = ("frame_id", "resolution_w", "resolution_h", "encoding", "bytes_b64",
                  "captured_at_ms", "exposure_us", "gain", "fov_deg", "fps")
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")


class CameraIngestionService:
    """Consume camera frames from MQTT, verify, decode, chunk and publish."""

    def __init__(self, vehicle_id: str = "veh-a1b2", sensor_id: str = "cam-01",
                 transport: Transport | None = None,
                 metrics: MetricsRegistry | None = None) -> None:
        self.vehicle_id = vehicle_id
        self.sensor_id = sensor_id
        self._transport: Transport = transport if transport is not None else InMemoryTransport()
        self.metrics = metrics if metrics is not None else MetricsRegistry()
        self._log = get_context_logger("data_pipeline.ingestion.camera_ingestion",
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
        """Subscribe to the camera MQTT topic; paho is imported lazily."""
        if not host:
            self._log.info("running offline: no MQTT broker configured")
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-untyped]
        except ImportError:
            self._log.warning("paho-mqtt not installed; camera MQTT subscription disabled")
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
        self.metrics.increment("camera.received")
        envelope: dict[str, Any] | None = dict(raw) if isinstance(raw, Mapping) else None
        if envelope is None:
            try:
                envelope = json.loads(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                envelope = None
            if not isinstance(envelope, dict):
                self.metrics.increment("camera.parse_failures")
                self._log.warning("message is not a JSON object envelope")
                return False
        errors = verify_envelope(envelope)
        if errors or not self._track_sequence(envelope):
            self.metrics.increment("camera.envelope_failures")
            self._log.warning("rejected %s: %s", envelope.get("message_id"),
                              "; ".join(errors) or "sequence discontinuity")
            return False
        _decoded, decode_errors = self._decode_payload(envelope["payload"])
        if decode_errors:
            self.metrics.increment("camera.payload_errors")
            self._log.warning("payload rejected (%s): %s", envelope.get("message_id"),
                              "; ".join(decode_errors))
            return False
        self._publish(envelope)
        return True

    def _track_sequence(self, envelope: Mapping[str, Any]) -> bool:
        """Per-sensor sequence continuity: reject duplicates/regressions, warn gaps."""
        seq = envelope.get("sequence_number")
        if not isinstance(seq, int):
            return False
        key = str(envelope.get("sensor_id", self.sensor_id))
        prev = self._last_sequence.get(key)
        self._last_sequence[key] = seq
        if prev is not None and seq <= prev:
            self.metrics.increment("camera.duplicates")
            return False
        if prev is not None and seq > prev + 1:
            self.metrics.increment("camera.sequence_gaps")
            self._log.warning("sequence gap on %s: %d → %d", key, prev, seq)
        return True

    def _decode_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Structurally check and normalize one camera payload."""
        errors = [f"payload missing {f}" for f in PAYLOAD_FIELDS if f not in payload]
        if payload.get("encoding") not in ("jpeg", "png"):
            errors.append(f"unsupported encoding: {payload.get('encoding')!r}")
        for field, low, high in (("resolution_w", 640, 3840), ("resolution_h", 480, 2160)):
            if not (isinstance(payload.get(field), int) and low <= payload[field] <= high):
                errors.append(f"{field} out of range [{low}, {high}]")
        b64 = payload.get("bytes_b64")
        if not isinstance(b64, str) or not _BASE64_RE.match(b64):
            errors.append("bytes_b64 is not base64")
        if errors:
            return {}, errors
        normalized = {f: payload[f] for f in PAYLOAD_FIELDS}
        normalized["decoded_bytes"] = (len(b64) // 4) * 3 - b64.count("=")
        return normalized, []

    def _publish(self, envelope: Mapping[str, Any]) -> None:
        """Publish the record, chunking first if it exceeds 1 MiB serialized."""
        if len(canonical_payload_json(envelope).encode("utf-8")) <= MAX_PAYLOAD_BYTES:
            self._transport.publish(KAFKA_TOPIC, dict(envelope))
            self.metrics.increment("camera.records_published")
            return
        payload = envelope["payload"]
        b64 = payload["bytes_b64"]
        parts = [b64[i:i + CHUNK_B64_CHARS] for i in range(0, len(b64), CHUNK_B64_CHARS)]
        seq, ts = int(envelope["sequence_number"]), int(envelope["timestamp_ms"])
        for index, part in enumerate(parts):
            chunk_payload = {"frame_id": payload["frame_id"], "chunk_index": index,
                             "chunk_total": len(parts), "chunk_b64": part}
            record = build_envelope(envelope["vehicle_id"], envelope["sensor_id"], SENSOR_TYPE, seq,
                                    chunk_payload, message_id=f"{envelope['message_id']}-c{index:04d}",
                                    timestamp_ms=ts)
            self._transport.publish(KAFKA_TOPIC, record)
        self.metrics.increment("camera.chunked_frames")

    def status(self) -> dict[str, Any]:
        """Health + metrics snapshot consumed by the ingestion manager."""
        snap = self.metrics.snapshot()
        return {"service": "camera", "sensor_id": self.sensor_id, "running": self._running,
                "mqtt_connected": self._mqtt_client is not None, "mqtt_topic": self.mqtt_topic,
                "kafka_topic": KAFKA_TOPIC, "metrics": {k: v for k, v in
                {**snap["counters"], **snap["gauges"]}.items() if k.startswith("camera.")}}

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
        self._log.info("camera ingestion stopped")


def _demo() -> None:
    """In-repo demo: one synthetic frame through the service, in-memory transport."""
    transport = InMemoryTransport()
    service = CameraIngestionService(vehicle_id="veh-a1b2", sensor_id="cam-01", transport=transport)
    service.start()
    payload = {"frame_id": "frame-000042", "resolution_w": 1920, "resolution_h": 1080,
               "encoding": "jpeg", "captured_at_ms": 1767196800000, "exposure_us": 20000,
               "gain": 1.8, "fov_deg": 120.0, "fps": 30.0,
               "bytes_b64": "9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNCwsL"}
    envelope = build_envelope("veh-a1b2", "cam-01", SENSOR_TYPE, 42, payload,
                              timestamp_ms=1767196800000)
    print(f"demo: accepted={service.handle_message(envelope)} "
          f"published={len(transport.published)} to {KAFKA_TOPIC}")
    service.stop()


if __name__ == "__main__":
    _demo()
