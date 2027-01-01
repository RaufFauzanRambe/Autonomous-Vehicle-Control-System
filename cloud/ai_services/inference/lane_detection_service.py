"""Lane detection service.

Detects lane boundaries from a camera frame (or from a binary lane mask
produced by the registered segmentation model).  When no model backend is
available the service falls back to a classical, fully deterministic CPU
pipeline:

    brightness mask -> bottom-half histogram peak search ->
    sliding-window point collection -> 2nd-order polynomial fit

Boundaries are polynomials of the form ``x = a*y^2 + b*y + c`` in pixel
space.  Derived metrics (curvature radius, lane width, lateral offset) are
converted to metres with configurable pixel scales.

Conventions
-----------
* ``lane_offset_m`` is positive when the vehicle sits **right** of the
  lane centre, negative when left.
* A perfectly straight lane has infinite curvature radius; the service
  reports ``None`` in that case rather than a meaningless huge number.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "lane_segnet_v3",
    "n_windows": 9,
    "window_margin_px": 60,
    "recenter_min_pixels": 60,
    "min_total_points": 30,
    "mask_threshold": 200,             # 0-255 brightness cut for lane pixels
    "meters_per_pixel_x": 0.0053,      # ≈ 3.7 m lane width over ~700 px
    "meters_per_pixel_y": 0.0417,      # ≈ 30 m ahead over ~720 px
    "min_lane_width_px": 80,
}


@dataclass
class LaneBoundary:
    """One fitted lane boundary (polynomial in pixel space)."""

    coefficients: Optional[Tuple[float, float, float]] = None  # a, b, c
    valid: bool = False
    num_points: int = 0
    confidence: float = 0.0

    def x_at(self, y: float) -> Optional[float]:
        """Horizontal position of the boundary at row *y* (pixels)."""
        if not self.valid or self.coefficients is None:
            return None
        a, b, c = self.coefficients
        return float(a * y * y + b * y + c)


@dataclass
class LaneDetectionResult:
    """Output of one ``detect_lanes`` call."""

    left: LaneBoundary = field(default_factory=LaneBoundary)
    right: LaneBoundary = field(default_factory=LaneBoundary)
    lane_width_px: Optional[float] = None
    lane_width_m: Optional[float] = None
    curvature_radius_m: Optional[float] = None
    lane_offset_m: Optional[float] = None
    frame_id: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        def boundary(b: LaneBoundary) -> Dict[str, Any]:
            return {
                "valid": b.valid,
                "coefficients": list(b.coefficients) if b.coefficients else None,
                "num_points": b.num_points,
                "confidence": round(b.confidence, 3),
            }

        return {
            "frame_id": self.frame_id,
            "left": boundary(self.left),
            "right": boundary(self.right),
            "lane_width_px": None if self.lane_width_px is None else round(self.lane_width_px, 1),
            "lane_width_m": None if self.lane_width_m is None else round(self.lane_width_m, 2),
            "curvature_radius_m": (None if self.curvature_radius_m is None
                                   else round(self.curvature_radius_m, 1)),
            "lane_offset_m": (None if self.lane_offset_m is None
                              else round(self.lane_offset_m, 3)),
            "latency_ms": round(self.latency_ms, 2),
        }


class LaneDetectionService:
    """Histogram + sliding-window lane fitting with model backend hook."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def detect_lanes(self, frame: np.ndarray,
                     frame_id: int = 0) -> LaneDetectionResult:
        """Fit left/right lane boundaries for one camera frame.

        Never raises: geometry faults produce invalid boundaries and are
        logged, so the planner can treat "no lane" explicitly.
        """
        started = time.perf_counter()
        result = LaneDetectionResult(frame_id=int(frame_id))
        try:
            if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
                raise ValueError("frame must be a 2-D or 3-D numpy array")

            binary = self._binary_mask(frame)
            left_x, right_x = self._histogram_peaks(binary)

            left_boundary = self._fit_boundary(binary, left_x)
            right_boundary = self._fit_boundary(binary, right_x)
            result.left, result.right = left_boundary, right_boundary

            if left_boundary.valid and right_boundary.valid:
                self._compute_metrics(binary.shape, result)
        except Exception as exc:  # noqa: BLE001 - degrade, never die
            logger.exception("LaneDetection: fault during lane fitting")
            result.left = LaneBoundary()
            result.right = LaneBoundary()

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        return result

    # ------------------------------------------------------------------ #
    # Pipeline steps (static where possible: unit-test targets)
    # ------------------------------------------------------------------ #
    def _binary_mask(self, frame: np.ndarray) -> np.ndarray:
        """Boolean mask of likely lane pixels (bright markings on road)."""
        gray = frame if frame.ndim == 2 else frame[:, :, :3].mean(axis=2)
        if np.issubdtype(gray.dtype, np.floating) and float(gray.max()) <= 1.0 + 1e-6:
            gray = gray * 255.0
        gray = gray.astype(np.float32)
        return gray > float(self.config["mask_threshold"])

    @staticmethod
    def _histogram_peaks(binary: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
        """Locate lane bases as the brightest columns of the bottom half."""
        height, width = binary.shape
        bottom = binary[height // 2:, :]
        col_sums = bottom.sum(axis=0)
        midpoint = width // 2

        left_sum = col_sums[:midpoint]
        right_sum = col_sums[midpoint:]
        left_x = int(np.argmax(left_sum)) if left_sum.max() > 0 else None
        right_x = int(np.argmax(right_sum) + midpoint) if right_sum.max() > 0 else None
        return left_x, right_x

    def _fit_boundary(self, binary: np.ndarray,
                      base_x: Optional[int]) -> LaneBoundary:
        """Slide windows up from *base_x* and fit a polynomial."""
        if base_x is None:
            return LaneBoundary()
        xs, ys = self._slide_windows(binary, base_x)
        if len(xs) < int(self.config["min_total_points"]):
            return LaneBoundary(num_points=len(xs))

        coeffs = self._fit_polynomial(ys, xs)
        if coeffs is None:
            return LaneBoundary(num_points=len(xs))

        # Confidence grows with the number of supporting pixels, saturating at 1.
        confidence = min(1.0, len(xs) / 800.0)
        return LaneBoundary(
            coefficients=coeffs,
            valid=True,
            num_points=len(xs),
            confidence=round(confidence, 3),
        )

    def _slide_windows(self, binary: np.ndarray,
                       base_x: int) -> Tuple[np.ndarray, np.ndarray]:
        """Collect lane-pixel coordinates with vertical sliding windows."""
        height, width = binary.shape
        n_windows = int(self.config["n_windows"])
        margin = int(self.config["window_margin_px"])
        min_pixels = int(self.config["recenter_min_pixels"])
        window_h = max(1, height // n_windows)

        xs: List[int] = []
        ys: List[int] = []
        x_current = base_x
        for win in range(n_windows):
            y_low = height - (win + 1) * window_h
            y_high = height - win * window_h
            x_low = max(0, x_current - margin)
            x_high = min(width, x_current + margin)

            window = binary[y_low:y_high, x_low:x_high]
            rows, cols = np.nonzero(window)
            if rows.size:
                xs.extend((cols + x_low).tolist())
                ys.extend((rows + y_low).tolist())
                if rows.size >= min_pixels:
                    x_current = int(np.mean(cols + x_low))

        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    @staticmethod
    def _fit_polynomial(ys: np.ndarray, xs: np.ndarray,
                        order: int = 2) -> Optional[Tuple[float, float, float]]:
        """Fit ``x = a*y^2 + b*y + c``; ``None`` when under-determined."""
        if len(xs) < 10 or len(np.unique(ys)) < order + 1:
            return None
        try:
            coeffs = np.polyfit(ys, xs, order)
        except (np.RankWarning, ValueError, TypeError):  # pragma: no cover
            return None
        if not np.all(np.isfinite(coeffs)):
            return None
        return tuple(float(c) for c in coeffs)

    @staticmethod
    def curvature_radius_m(coefficients: Tuple[float, float, float],
                           y_eval_px: float,
                           meters_per_pixel_x: float,
                           meters_per_pixel_y: float) -> Optional[float]:
        """Curvature radius (m) at *y_eval_px*; ``None`` for straight lines."""
        a, b, _c = coefficients
        # Convert the pixel-space polynomial into metre space.
        a_m = a * meters_per_pixel_x / (meters_per_pixel_y ** 2)
        b_m = b * meters_per_pixel_x / meters_per_pixel_y
        y_m = y_eval_px * meters_per_pixel_y

        denom = 2.0 * a_m * y_m + b_m
        if abs(denom) < 1e-9:
            return None  # effectively straight
        numerator = (1.0 + denom ** 2) ** 1.5
        return float(numerator / abs(2.0 * a_m * y_m + b_m))

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #
    def _compute_metrics(self, shape: Tuple[int, ...],
                         result: LaneDetectionResult) -> None:
        height, width = shape[:2]
        y_eval = float(height - 1)
        left_x = result.left.x_at(y_eval)
        right_x = result.right.x_at(y_eval)
        if left_x is None or right_x is None:
            return

        width_px = right_x - left_x
        if width_px >= float(self.config["min_lane_width_px"]):
            mx = float(self.config["meters_per_pixel_x"])
            result.lane_width_px = float(width_px)
            result.lane_width_m = float(width_px * mx)

            lane_centre = (left_x + right_x) / 2.0
            image_centre = (width - 1) / 2.0
            # Positive => lane centre left of vehicle => vehicle right of centre.
            result.lane_offset_m = float((image_centre - lane_centre) * mx)

        if result.left.coefficients is not None:
            result.curvature_radius_m = self.curvature_radius_m(
                result.left.coefficients, y_eval,
                float(self.config["meters_per_pixel_x"]),
                float(self.config["meters_per_pixel_y"]),
            )
