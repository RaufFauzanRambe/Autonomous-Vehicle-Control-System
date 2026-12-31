"""Ingestion manager: composition root for the four sensor ingestion services.

Builds the camera / lidar / radar / GPS ingestion services with one shared
injectable transport (Kafka when available, otherwise the in-memory no-op
stub — ``confluent_kafka`` is imported lazily inside
:func:`data_pipeline.ingestion.ingestion_logger.build_kafka_transport`) and
one shared :class:`MetricsRegistry`, starts/stops them together, exposes
per-service health status and logs periodic stats through the JSON logger.

Runnable without any broker installed::

    python -m data_pipeline.ingestion.ingestion_manager     # from the cloud/ dir

which drives one synthetic message per sensor through the in-memory
transport.  Broker settings default to the ``mqtt:``/``kafka:`` sections of
``cloud_config.yaml``.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any

from data_pipeline.ingestion.camera_ingestion import CameraIngestionService
from data_pipeline.ingestion.gps_ingestion import GpsIngestionService
from data_pipeline.ingestion.ingestion_logger import (InMemoryTransport, MetricsRegistry,
    Transport, build_envelope, build_kafka_transport, get_context_logger)
from data_pipeline.ingestion.lidar_ingestion import LidarIngestionService
from data_pipeline.ingestion.radar_ingestion import RadarIngestionService


@dataclass
class IngestionManagerConfig:
    """Deployment settings; defaults mirror ``cloud_config.yaml``."""

    vehicle_id: str = "veh-a1b2"
    camera_sensor_id: str = "cam-01"
    lidar_sensor_id: str = "lidar-01"
    radar_sensor_id: str = "radar-01"
    gps_sensor_id: str = "gps-01"
    mqtt_host: str | None = None        # None ⇒ offline mode (no MQTT subscription)
    mqtt_port: int = 1883
    mqtt_username: str | None = None
    mqtt_password: str | None = None
    mqtt_tls: bool = False
    kafka_bootstrap_servers: str = "kafka.avcs.internal:9092"
    use_kafka: bool = False             # False ⇒ in-memory transport stub
    stats_interval_s: float = 30.0      # 0 disables the periodic stats thread


class IngestionManager:
    """Compose, supervise and report on the four ingestion services."""

    def __init__(self, config: IngestionManagerConfig | None = None,
                 transport: Transport | None = None) -> None:
        self.config = config if config is not None else IngestionManagerConfig()
        if transport is not None:
            self._transport: Transport = transport
        elif self.config.use_kafka:
            self._transport = build_kafka_transport(self.config.kafka_bootstrap_servers)
        else:
            self._transport = InMemoryTransport()
        self.metrics = MetricsRegistry()
        self._log = get_context_logger("data_pipeline.ingestion.ingestion_manager",
                                       vehicle_id=self.config.vehicle_id)
        self._services = {
            "camera": CameraIngestionService(self.config.vehicle_id,
                                             self.config.camera_sensor_id,
                                             transport=self._transport,
                                             metrics=self.metrics),
            "lidar": LidarIngestionService(self.config.vehicle_id,
                                           self.config.lidar_sensor_id,
                                           transport=self._transport,
                                           metrics=self.metrics),
            "radar": RadarIngestionService(self.config.vehicle_id,
                                           self.config.radar_sensor_id,
                                           transport=self._transport,
                                           metrics=self.metrics),
            "gps": GpsIngestionService(self.config.vehicle_id,
                                       self.config.gps_sensor_id,
                                       transport=self._transport,
                                       metrics=self.metrics),
        }
        self._running = False
        self._stats_stop = threading.Event()
        self._stats_thread: threading.Thread | None = None

    @property
    def services(self) -> dict[str, Any]:
        """The four ingestion services keyed by sensor type."""
        return dict(self._services)

    @property
    def transport(self) -> Transport:
        """The transport shared by all four services."""
        return self._transport

    def start(self) -> bool:
        """Start every service (MQTT subscription when a broker host is set)."""
        self._running = True
        mqtt_args = (self.config.mqtt_host, self.config.mqtt_port, self.config.mqtt_username,
                     self.config.mqtt_password, self.config.mqtt_tls)
        for service in self._services.values():
            service.start(*mqtt_args)
        if self.config.stats_interval_s > 0:
            self._stats_stop.clear()
            self._stats_thread = threading.Thread(target=self._stats_loop, name="avcs-ingest-stats",
                                                  daemon=True)
            self._stats_thread.start()
        self._log.info("ingestion manager started (%s transport)",
                       type(self._transport).__name__)
        return self._running

    def stop(self) -> None:
        """Gracefully stop every service and the periodic stats thread."""
        for service in self._services.values():
            service.stop()
        self._stats_stop.set()
        if self._stats_thread is not None:
            self._stats_thread.join(timeout=5.0)
            self._stats_thread = None
        self._running = False
        self._log.info("ingestion manager stopped")

    def health(self) -> dict[str, Any]:
        """Per-service health status plus an overall running flag."""
        statuses = {sensor_type: service.status()
                    for sensor_type, service in self._services.items()}
        return {"running": self._running,
                "all_services_running": all(s["running"] for s in statuses.values()),
                "services": statuses}

    def log_stats(self) -> dict[str, dict[str, float]]:
        """Log and return the shared metrics snapshot."""
        snapshot = self.metrics.snapshot()
        self._log.info("ingestion stats: %s", json.dumps(snapshot, sort_keys=True))
        return snapshot

    def _stats_loop(self) -> None:
        """Periodic stats logging while the manager is running."""
        while not self._stats_stop.wait(self.config.stats_interval_s):
            self.log_stats()


def _demo() -> None:
    """Run one synthetic message per sensor through the in-memory transport."""
    manager = IngestionManager()  # offline defaults: no brokers required
    manager.start()
    now = 1767196800000
    messages = [
        ("camera", "cam-01", 42, {"frame_id": "frame-000042", "resolution_w": 1920,
                                  "resolution_h": 1080, "encoding": "jpeg",
                                  "bytes_b64": "9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgc",
                                  "captured_at_ms": now, "exposure_us": 20000, "gain": 1.8,
                                  "fov_deg": 120.0, "fps": 30.0}),
        ("lidar", "lidar-01", 17, {"scan_id": "scan-000017", "points": [
            {"x": 1.0, "y": -0.5, "z": 0.1, "intensity": 41},
            {"x": 2.0, "y": -1.0, "z": 0.2, "intensity": 42}],
            "num_points": 2, "rings": 32, "horizontal_fov_deg": 360.0,
            "vertical_fov_deg": 30.0, "point_format": "xyz_i"}),
        ("radar", "radar-01", 73, {"sweep_id": "sweep-000073", "tracks": [
            {"track_id": "t-01", "range_m": 42.5, "range_rate_mps": -8.2,
             "azimuth_deg": -12.5, "elevation_deg": 2.0, "rcs_sqm": 3.1,
             "snr_db": 18.5, "status": "confirmed"}]}),
        ("gps", "gps-01", 1201, {"latitude": 37.7749, "longitude": -122.4194,
                                 "altitude_m": 52.0, "fix_type": "3d", "hdop": 1.2,
                                 "satellites": 11, "speed_mps": 8.4, "heading_deg": 95.5}),
    ]
    for sensor_type, sensor_id, sequence, payload in messages:
        envelope = build_envelope("veh-a1b2", sensor_id, sensor_type, sequence, payload,
                                 timestamp_ms=now)
        accepted = manager.services[sensor_type].handle_message(envelope)
        print(f"demo: {sensor_type:6s} accepted={accepted}")
    published = Counter(topic for topic, _record in manager.transport.published)  # type: ignore[attr-defined]
    print(f"demo: kafka records published per topic={dict(published)}")
    manager.log_stats()
    print(f"demo: health={json.dumps(manager.health(), sort_keys=True)}")
    manager.stop()


if __name__ == "__main__":
    _demo()
