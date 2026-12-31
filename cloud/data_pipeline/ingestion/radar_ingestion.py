"""Radar ingestion: MQTT → envelope verification → Kafka ``avcs.raw.radar``.

Subscribes ``avcs/vehicle/{vehicle_id}/sensor/radar`` (QoS 1), verifies the
envelope (SHA-256 checksum + sequence continuity), decodes radar sweeps
(``sweep_id`` plus ``tracks`` with range, range rate, azimuth/elevation, RCS,
SNR and new/confirmed/lost status) and publishes through an injectable
transport (default: in-memory no-op stub).  Track payloads are compact
(≤ 1024 tracks per sweep), so no chunking is needed to stay under MQTT
``max_payload_bytes``; ``paho.mqtt`` is imported lazily and helpers come from
the shared kernel :mod:`...ingestion_logger`.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from data_pipeline.ingestion.ingestion_logger import (InMemoryTransport, MetricsRegistry,
    Transport, build_envelope, get_context_logger, verify_envelope)

SENSOR_TYPE = "radar"
KAFKA_TOPIC = "avcs.raw.radar"
MQTT_TOPIC_TEMPLATE = "avcs/vehicle/{vehicle_id}/sensor/{sensor_type}"
MQTT_QOS = 1                              # mqtt.qos (cloud_config.yaml)
MAX_TRACKS_PER_SWEEP = 1024
TRACK_STATUSES = ("new", "confirmed", "lost")
TRACK_FIELDS = ("track_id", "range_m", "range_rate_mps", "azimuth_deg", "elevation_deg",
                "rcs_sqm", "snr_db", "status")
_TRACK_BOUNDS = {"range_m": (0.0, 250.0), "range_rate_mps": (-75.0, 75.0),
                 "azimuth_deg": (-60.0, 60.0), "elevation_deg": (-20.0, 20.0),
                 "snr_db": (-20.0, 100.0)}


class RadarIngestionService:
    """Consume radar sweeps from MQTT, verify, decode and publish."""

    def __init__(self, vehicle_id: str = "veh-a1b2", sensor_id: str = "radar-01",
                 transport: Transport | None = None,
                 metrics: MetricsRegistry | None = None) -> None:
        self.vehicle_id = vehicle_id
        self.sensor_id = sensor_id
        self._transport: Transport = transport if transport is not None else InMemoryTransport()
        self.metrics = metrics if metrics is not None else MetricsRegistry()
        self._log = get_context_logger("data_pipeline.ingestion.radar_ingestion",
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
        """Subscribe to the radar MQTT topic; paho is imported lazily."""
        if not host:
            self._log.info("running offline: no MQTT broker configured")
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore[import-untyped]
        except ImportError:
            self._log.warning("paho-mqtt not installed; radar MQTT subscription disabled")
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
        self.metrics.increment("radar.received")
        envelope = dict(raw) if isinstance(raw, Mapping) else self._parse_json(raw)
        if envelope is None:
            self.metrics.increment("radar.parse_failures")
            self._log.warning("message is not a JSON object envelope")
            return False
        errors = verify_envelope(envelope)
        if errors or not self._track_sequence(envelope):
            self.metrics.increment("radar.envelope_failures")
            self._log.warning("rejected %s: %s", envelope.get("message_id"),
                              "; ".join(errors) or "sequence discontinuity")
            return False
        decoded, decode_errors = self._decode_payload(envelope["payload"])
        if decode_errors:
            self.metrics.increment("radar.payload_errors")
            self._log.warning("payload rejected (%s): %s", envelope.get("message_id"),
                              "; ".join(decode_errors))
            return False
        self._transport.publish(KAFKA_TOPIC, dict(envelope))
        self.metrics.increment("radar.records_published")
        self.metrics.set("radar.last_track_count", float(decoded["track_count"]))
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
            self.metrics.increment("radar.duplicates")
            return False
        if seq > prev + 1:
            self.metrics.increment("radar.sequence_gaps")
            self._log.warning("sequence gap on %s: %d → %d", key, prev, seq)
        return True

    def _decode_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Structurally check and normalize one radar sweep payload."""
        errors: list[str] = []
        if "sweep_id" not in payload:
            errors.append("payload missing sweep_id")
        tracks = payload.get("tracks")
        if not isinstance(tracks, list):
            return {}, errors + ["tracks must be an array"]
        if len(tracks) > MAX_TRACKS_PER_SWEEP:
            errors.append(f"more than {MAX_TRACKS_PER_SWEEP} tracks in one sweep")
        for track in tracks:
            if not isinstance(track, Mapping) or any(f not in track for f in TRACK_FIELDS):
                errors.append("track missing required fields")
                continue
            if track.get("status") not in TRACK_STATUSES:
                errors.append(f"invalid track status: {track.get('status')!r}")
            for field, (low, high) in _TRACK_BOUNDS.items():
                value = track.get(field)
                if not (isinstance(value, (int, float)) and low <= value <= high):
                    errors.append(f"track {track.get('track_id')} {field} out of bounds")
        if errors:
            return {}, errors
        return {"sweep_id": payload["sweep_id"], "track_count": len(tracks),
                "statuses": {status: sum(1 for t in tracks if t.get("status") == status)
                             for status in TRACK_STATUSES}}, []

    def status(self) -> dict[str, Any]:
        """Health + metrics snapshot consumed by the ingestion manager."""
        snap = self.metrics.snapshot()
        return {"service": "radar", "sensor_id": self.sensor_id, "running": self._running,
                "mqtt_connected": self._mqtt_client is not None, "mqtt_topic": self.mqtt_topic,
                "kafka_topic": KAFKA_TOPIC,
                "metrics": {k: v for k, v in {**snap["counters"], **snap["gauges"]}.items()
                            if k.startswith("radar.")}}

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
        self._log.info("radar ingestion stopped")
