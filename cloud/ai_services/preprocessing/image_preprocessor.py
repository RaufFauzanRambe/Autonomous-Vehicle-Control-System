"""Camera frame preprocessing for the inference services.

Converts raw camera frames into model-ready tensors:

    validate -> undistort (optional, needs camera intrinsics)
    -> resize -> normalize -> HWC→CHW -> batch dimension

The module deliberately depends only on NumPy.  Lens undistortion uses
OpenCV when available and is a documented passthrough otherwise, so the
pipeline stays runnable (and testable) on minimal hosts.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "width": 640,
    "height": 640,
    "bgr_to_rgb": True,
    "normalize": True,
    "mean": [0.485, 0.456, 0.406],     # ImageNet statistics
    "std": [0.229, 0.224, 0.225],
}


class ImagePreprocessor:
    """Frame conditioning shared by all camera-based models."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}
        self._mean = np.asarray(self.config["mean"], dtype=np.float32)
        self._std = np.asarray(self.config["std"], dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Validation (public static: unit-test target)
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
        if not (frame.dtype == np.uint8 or np.issubdtype(frame.dtype, np.floating)):
            raise ValueError(f"unsupported dtype: {frame.dtype}")

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Return a normalized ``(1, 3, H, W)`` float32 tensor."""
        self.validate_frame(frame)

        image = frame if frame.ndim == 3 else frame[:, :, None]
        if image.shape[2] == 1:                              # grayscale → 3ch
            image = np.repeat(image, 3, axis=2)
        if image.shape[2] == 4:                              # drop alpha
            image = image[:, :, :3]

        if self.config["bgr_to_rgb"]:
            image = image[:, :, ::-1]

        image = self._resize(image, int(self.config["height"]), int(self.config["width"]))

        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32)

        if self.config["normalize"]:
            image = (image - self._mean) / self._std

        tensor = np.transpose(image, (2, 0, 1))              # HWC → CHW
        return tensor[None, ...]                             # add batch dim

    # ------------------------------------------------------------------ #
    # Lens undistortion
    # ------------------------------------------------------------------ #
    @staticmethod
    def undistort(frame: np.ndarray,
                  camera_matrix: np.ndarray,
                  dist_coeffs: np.ndarray) -> np.ndarray:
        """Remove lens distortion using OpenCV when available.

        Without OpenCV the frame is returned unchanged and a warning is
        logged once — deployment images must ship ``opencv-python-headless``.
        """
        try:
            import cv2  # optional dependency
        except ImportError:
            logger.warning("OpenCV unavailable: undistort() is a passthrough")
            return frame
        return cv2.undistort(frame, camera_matrix, dist_coeffs)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
        """Nearest-neighbour resize without a cv2 dependency."""
        if image.shape[0] == height and image.shape[1] == width:
            return image
        rows = np.linspace(0, image.shape[0] - 1, height).astype(int)
        cols = np.linspace(0, image.shape[1] - 1, width).astype(int)
        return image[np.ix_(rows, cols)]

    @staticmethod
    def to_chw(frame: np.ndarray) -> np.ndarray:
        """HWC → CHW conversion helper (no batch dimension)."""
        if frame.ndim != 3:
            raise ValueError("to_chw expects a 3-D HWC array")
        return np.transpose(frame, (2, 0, 1))
