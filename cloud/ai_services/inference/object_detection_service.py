"""Object detection inference service for the AV perception stack.

Runs the registered object-detection model (see ``ai_services/model_registry``)
over camera frames and returns driving-relevant detections: vehicles,
vulnerable road users, traffic lights and signs.

Backends
--------
``onnx``
    Executes the registered ONNX model via ``onnxruntime`` when the runtime
    and the model artifact are available.
``fallback``
    Deterministic no-inference backend used when no runtime or artifact is
    present (unit tests, CI, cold standby).  It yields zero detections but
    keeps the service interface alive so the pipeline degrades gracefully.

Safety note
-----------
This service is a perception *input* to the planning stack.  It never raises
on inference errors: faults are logged, recorded in the result, and the
caller receives an empty result so downstream stages can apply fail-safe
behaviour.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Vehicle-domain label set (a driving-focused subset of COCO classes).
CLASS_LABELS: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "bus",
    5: "truck",
    6: "traffic_light",
    7: "stop_sign",
    8: "road_block",
    9: "animal",
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "yolov8s_av",
    "model_version": "1.4.2",
    "model_path": None,               # set from model_config.yaml in deployment
    "backend": "auto",                # "auto" | "onnx" | "fallback"
    "providers": ["CPUExecutionProvider"],
    "confidence_threshold": 0.55,
    "nms_iou_threshold": 0.45,
    "max_detections": 100,
    "input_size": [640, 640],         # [height, width] expected by the model
}


@dataclass
class Detection:
    """A single detection in image space (pixel coordinates)."""

    class_id: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x, y, width, height
    distance_m: Optional[float] = None       # estimated depth, when available

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict form used for MQTT payloads and prediction logging."""
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "distance_m": None if self.distance_m is None else round(float(self.distance_m), 2),
        }


@dataclass
class DetectionResult:
    """Output of one ``detect`` call."""

    detections: List[Detection] = field(default_factory=list)
    frame_id: int = 0
    latency_ms: float = 0.0
    backend: str = "fallback"
    errors: List[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.detections)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "count": self.count,
            "backend": self.backend,
            "latency_ms": round(self.latency_ms, 2),
            "detections": [d.to_dict() for d in self.detections],
            "errors": list(self.errors),
        }


class ObjectDetectionService:
    """Model-backed object detection with graceful degradation."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}
        self._session = None            # onnxruntime InferenceSession
        self._input_name: Optional[str] = None
        self.backend: str = "fallback"
        self._load_error: Optional[str] = None
        self._warned_fallback = False
        if self.config.get("backend") != "fallback":
            self.load_model()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def load_model(self) -> bool:
        """Attempt to load the ONNX model; fall back when unavailable.

        Returns ``True`` when the ONNX backend is active.
        """
        try:
            import onnxruntime as ort  # optional dependency, lazy import
        except ImportError:
            self._load_error = "onnxruntime is not installed"
            self.backend = "fallback"
            logger.warning("ObjectDetection: onnxruntime unavailable, using fallback backend")
            return False

        model_path = self.config.get("model_path")
        if not model_path:
            self._load_error = "no model_path configured"
            self.backend = "fallback"
            return False

        try:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                model_path, sess_options=options, providers=self.config["providers"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.backend = "onnx"
            logger.info("ObjectDetection: loaded %s from %s",
                        self.config["model_name"], model_path)
            return True
        except Exception as exc:  # noqa: BLE001 - any load failure degrades
            self._load_error = str(exc)
            self._session = None
            self.backend = "fallback"
            logger.error("ObjectDetection: model load failed (%s), using fallback", exc)
            return False

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def detect(self, frame: np.ndarray, frame_id: Optional[int] = None) -> DetectionResult:
        """Run detection over one camera frame.

        Never raises: validation/inference faults are captured in
        ``DetectionResult.errors``.
        """
        frame_id = int(frame_id) if frame_id is not None else int(time.monotonic() * 1000)
        started = time.perf_counter()
        detections: List[Detection] = []
        errors: List[str] = []

        try:
            self.validate_frame(frame)
            if self.backend == "onnx" and self._session is not None:
                detections = self._infer_onnx(frame)
            else:
                if not self._warned_fallback:
                    logger.warning(
                        "ObjectDetection: running fallback backend (reason=%s)",
                        self._load_error or "forced by config",
                    )
                    self._warned_fallback = True
        except Exception as exc:  # noqa: BLE001 - degrade, never die
            logger.exception("ObjectDetection: inference fault")
            errors.append(f"object_detection: {exc}")

        detections = self._postprocess(detections)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            detections=detections,
            frame_id=frame_id,
            latency_ms=latency_ms,
            backend=self.backend,
            errors=errors,
        )

    # ------------------------------------------------------------------ #
    # Validation / geometry helpers (public static: unit-test targets)
    # ------------------------------------------------------------------ #
    @staticmethod
    def validate_frame(frame: Any) -> None:
        """Raise ``ValueError`` unless *frame* is a usable image array."""
        if not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a numpy.ndarray")
        if frame.ndim not in (2, 3):
            raise ValueError(f"frame must be 2-D or 3-D, got ndim={frame.ndim}")
        if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
            raise ValueError(f"unsupported channel count: {frame.shape[2]}")
        if frame.shape[0] < 8 or frame.shape[1] < 8:
            raise ValueError(f"frame too small: {frame.shape[:2]}")
        if frame.dtype == np.uint8:
            pass
        elif np.issubdtype(frame.dtype, np.floating):
            if frame.size and (float(frame.min()) < 0.0 or float(frame.max()) > 1.0 + 1e-6):
                # Tolerate 0-255 float images; only reject clearly invalid data.
                if float(frame.max()) > 256.0:
                    raise ValueError("float frame values exceed [0, 255] range")
        else:
            raise ValueError(f"unsupported dtype: {frame.dtype}")

    @staticmethod
    def iou(a: Tuple[float, float, float, float],
            b: Tuple[float, float, float, float]) -> float:
        """Intersection-over-union for two ``(x, y, w, h)`` boxes."""
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
            return 0.0
        x1, y1 = max(ax, bx), max(ay, by)
        x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def non_max_suppression(detections: List[Detection],
                            iou_threshold: float = 0.45) -> List[Detection]:
        """Greedy NMS keeping highest-confidence boxes, sorted by confidence."""
        order = sorted(range(len(detections)), key=lambda i: detections[i].confidence, reverse=True)
        suppressed: set = set()
        keep: List[Detection] = []
        for i in order:
            if i in suppressed:
                continue
            keep.append(detections[i])
            for j in order:
                if j == i or j in suppressed:
                    continue
                if ObjectDetectionService.iou(detections[i].bbox, detections[j].bbox) > iou_threshold:
                    suppressed.add(j)
        return keep

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _postprocess(self, detections: List[Detection]) -> List[Detection]:
        """Threshold, NMS and cap the raw detection list."""
        threshold = float(self.config["confidence_threshold"])
        detections = [d for d in detections if d.confidence >= threshold]
        detections = self.non_max_suppression(detections, float(self.config["nms_iou_threshold"]))
        max_det = int(self.config["max_detections"])
        return detections[:max_det]

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Letterbox-free square resize to the model input, NCHW float32."""
        h, w = self.config["input_size"]
        img = frame if frame.ndim == 3 else frame[:, :, None]
        if img.shape[2] == 1:                      # expand grayscale to 3 channels
            img = np.repeat(img, 3, axis=2)
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        # Nearest-neighbour resize (no cv2 dependency).
        rows = np.linspace(0, img.shape[0] - 1, h).astype(int)
        cols = np.linspace(0, img.shape[1] - 1, w).astype(int)
        img = img[np.ix_(rows, cols)]
        img = np.transpose(img, (2, 0, 1))         # HWC -> CHW
        return img[None, ...].astype(np.float32)   # add batch dimension

    def _infer_onnx(self, frame: np.ndarray) -> List[Detection]:
        """Run the ONNX session and decode YOLO-style output rows.

        The exported model emits rows of ``[x_center, y_center, w, h,
        objectness, class_0 .. class_N]`` in pixel space of the network
        input.  Adjust ``_decode_rows`` if the export layout changes.
        """
        tensor = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: tensor})
        rows = np.asarray(outputs[0]).reshape(-1, 5 + len(CLASS_LABELS))
        scale_x = frame.shape[1] / float(self.config["input_size"][1])
        scale_y = frame.shape[0] / float(self.config["input_size"][0])
        return self._decode_rows(rows, scale_x, scale_y)

    def _decode_rows(self, rows: np.ndarray,
                     scale_x: float, scale_y: float) -> List[Detection]:
        detections: List[Detection] = []
        for row in rows:
            xc, yc, w, h, obj_conf = row[:5]
            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            confidence = float(obj_conf * class_scores[class_id])
            if confidence < float(self.config["confidence_threshold"]):
                continue
            bbox = (
                float((xc - w / 2.0) * scale_x),
                float((yc - h / 2.0) * scale_y),
                float(w * scale_x),
                float(h * scale_y),
            )
            detections.append(Detection(
                class_id=class_id,
                label=CLASS_LABELS.get(class_id, f"class_{class_id}"),
                confidence=confidence,
                bbox=bbox,
            ))
        return detections
