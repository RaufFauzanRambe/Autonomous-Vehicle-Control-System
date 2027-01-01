"""Perception pipeline orchestrator.

The ``InferenceManager`` owns the lifecycle of the individual inference
services and runs them as one perception pass over a synchronized sensor
set (camera frame + LiDAR sweep + traffic history).

Design rules
------------
* **Stage isolation.** A failure in one service degrades that capability
  only, never the whole pipeline.  Faults are surfaced in
  ``PerceptionResult.errors`` and through the ``on_stage_latency`` hook
  for the monitoring stack.
* **Lazy construction.** Services (and their models) are instantiated on
  first use so an unavailable backend never blocks manager creation.
* **No threads here.** The manager is single-shot per sensor cycle; the
  caller (sensor driver loop) decides the scheduling.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ai_services.inference.lane_detection_service import (
    LaneDetectionResult,
    LaneDetectionService,
)
from ai_services.inference.object_detection_service import (
    Detection,
    DetectionResult,
    ObjectDetectionService,
)
from ai_services.inference.obstacle_detection_service import (
    Obstacle,
    ObstacleDetectionService,
)
from ai_services.inference.traffic_prediction_service import (
    TrafficPrediction,
    TrafficPredictionService,
)

logger = logging.getLogger(__name__)

StageLatencyHook = Callable[[str, float], None]


@dataclass
class PerceptionResult:
    """Aggregated output of one perception pass."""

    frame_id: int
    timestamp: str
    detections: List[Detection] = field(default_factory=list)
    lanes: Optional[LaneDetectionResult] = None
    obstacles: List[Obstacle] = field(default_factory=list)
    traffic: Optional[TrafficPrediction] = None
    total_latency_ms: float = 0.0
    stage_latencies_ms: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        """Compact view for logs, MQTT and dashboards."""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "num_detections": len(self.detections),
            "lanes_valid": bool(self.lanes and self.lanes.left.valid and self.lanes.right.valid),
            "num_obstacles": len(self.obstacles),
            "congestion": self.traffic.congestion_level if self.traffic else None,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "stage_latencies_ms": {k: round(v, 2) for k, v in self.stage_latencies_ms.items()},
            "errors": list(self.errors),
        }


class InferenceManager:
    """Runs the perception pipeline with per-stage degradation."""

    def __init__(self,
                 config: Optional[Dict[str, Any]] = None,
                 on_stage_latency: Optional[StageLatencyHook] = None) -> None:
        self.config: Dict[str, Any] = config or {}
        self._on_stage_latency = on_stage_latency
        self._frame_counter = 0
        self._lock = threading.Lock()

        self._object_detection: Optional[ObjectDetectionService] = None
        self._lane_detection: Optional[LaneDetectionService] = None
        self._obstacle_detection: Optional[ObstacleDetectionService] = None
        self._traffic_prediction: Optional[TrafficPredictionService] = None

    # ------------------------------------------------------------------ #
    # Lazy service accessors
    # ------------------------------------------------------------------ #
    @property
    def object_detection(self) -> ObjectDetectionService:
        if self._object_detection is None:
            self._object_detection = ObjectDetectionService(
                self.config.get("object_detection"))
        return self._object_detection

    @property
    def lane_detection(self) -> LaneDetectionService:
        if self._lane_detection is None:
            self._lane_detection = LaneDetectionService(
                self.config.get("lane_detection"))
        return self._lane_detection

    @property
    def obstacle_detection(self) -> ObstacleDetectionService:
        if self._obstacle_detection is None:
            self._obstacle_detection = ObstacleDetectionService(
                self.config.get("obstacle_detection"))
        return self._obstacle_detection

    @property
    def traffic_prediction(self) -> TrafficPredictionService:
        if self._traffic_prediction is None:
            self._traffic_prediction = TrafficPredictionService(
                self.config.get("traffic_prediction"))
        return self._traffic_prediction

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def warmup(self) -> Dict[str, Dict[str, Any]]:
        """Force service construction & model loading; report availability."""
        with self._lock:
            services = {
                "object_detection": self.object_detection,
                "lane_detection": self.lane_detection,
                "obstacle_detection": self.obstacle_detection,
                "traffic_prediction": self.traffic_prediction,
            }
        report: Dict[str, Dict[str, Any]] = {}
        for name, service in services.items():
            try:
                backend = getattr(service, "backend", "analytical")
                report[name] = {"available": True, "backend": backend}
            except Exception as exc:  # noqa: BLE001
                report[name] = {"available": False, "error": str(exc)}
        logger.info("InferenceManager warmup: %s", report)
        return report

    def healthcheck(self) -> Dict[str, Dict[str, Any]]:
        """Same report shape as :meth:`warmup`, without side effects."""
        return self.warmup()

    def shutdown(self) -> None:
        """Drop service references so a new config can be loaded."""
        with self._lock:
            self._object_detection = None
            self._lane_detection = None
            self._obstacle_detection = None
            self._traffic_prediction = None
        logger.info("InferenceManager shut down")

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #
    def run_pipeline(self,
                     camera_frame: Optional[Any] = None,
                     point_cloud: Optional[Any] = None,
                     speed_history_kmh: Optional[List[float]] = None,
                     occupancy_history: Optional[List[float]] = None,
                     frame_id: Optional[int] = None) -> PerceptionResult:
        """One perception pass over the available sensor inputs.

        Each stage runs only when its input is present, so a camera-only
        cycle skips LiDAR stages cleanly.
        """
        with self._lock:
            self._frame_counter += 1
            counter = self._frame_counter

        result = PerceptionResult(
            frame_id=int(frame_id) if frame_id is not None else counter,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        )
        started = time.perf_counter()

        if camera_frame is not None:
            det: DetectionResult = self._run_stage(
                "object_detection", result, lambda: self.object_detection.detect(
                    camera_frame, result.frame_id))
            result.detections = det.detections if det is not None else []

            lanes = self._run_stage(
                "lane_detection", result, lambda: self.lane_detection.detect_lanes(
                    camera_frame, result.frame_id))
            result.lanes = lanes

        if point_cloud is not None:
            obstacles = self._run_stage(
                "obstacle_detection", result, lambda: self.obstacle_detection.detect(
                    point_cloud))
            result.obstacles = obstacles or []

        if speed_history_kmh:
            traffic = self._run_stage(
                "traffic_prediction", result, lambda: self.traffic_prediction.predict(
                    speed_history_kmh, occupancy_history))
            result.traffic = traffic

        result.total_latency_ms = (time.perf_counter() - started) * 1000.0
        return result

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _run_stage(self, stage: str, result: PerceptionResult,
                   fn: Callable[[], Any]) -> Any:
        """Run one stage: measure latency, capture faults, notify monitor."""
        started = time.perf_counter()
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - isolate stage faults
            logger.exception("InferenceManager: stage %s failed", stage)
            result.errors.append(f"{stage}: {exc}")
            value = None
        finally:
            latency_ms = (time.perf_counter() - started) * 1000.0
            result.stage_latencies_ms[stage] = latency_ms
            if self._on_stage_latency is not None:
                try:
                    self._on_stage_latency(stage, latency_ms)
                except Exception:  # noqa: BLE001 - monitoring must not break us
                    logger.debug("on_stage_latency hook failed", exc_info=True)
        return value
