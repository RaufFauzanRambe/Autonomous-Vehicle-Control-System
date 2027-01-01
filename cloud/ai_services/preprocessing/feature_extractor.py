"""Feature extraction utilities.

Turns raw sensor readings into compact feature dictionaries used by the
traffic forecaster, the monitoring stack and the log-based analytics:

* :meth:`statistical_features` – distribution summary of any numeric series
* :meth:`histogram_features`   – brightness/entropy summary of an image
* :meth:`timeseries_features`  – trend, slope and volatility of a series

All methods are deterministic pure functions — safe to call from any
thread, and trivially unit-testable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


class FeatureExtractor:
    """Static feature builders shared across the AI services."""

    # ------------------------------------------------------------------ #
    # Numeric series
    # ------------------------------------------------------------------ #
    @staticmethod
    def statistical_features(values: Sequence[float]) -> Dict[str, float]:
        """Distribution summary of a numeric series.

        Returns an empty dict for empty input (never raises).
        """
        array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
        if array.size == 0:
            return {"count": 0}
        percentiles = np.percentile(array, [10, 50, 90])
        return {
            "count": int(array.size),
            "mean": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
            "p10": float(percentiles[0]),
            "p50": float(percentiles[1]),
            "p90": float(percentiles[2]),
        }

    # ------------------------------------------------------------------ #
    # Images
    # ------------------------------------------------------------------ #
    @staticmethod
    def histogram_features(image: np.ndarray, bins: int = 32) -> Dict[str, Any]:
        """Normalized intensity histogram + entropy of an image."""
        if image.ndim not in (2, 3):
            raise ValueError("image must be a 2-D or 3-D array")
        gray = image if image.ndim == 2 else image[:, :, :3].mean(axis=2)
        gray = gray.astype(np.float64)
        if gray.max() <= 1.0 + 1e-9:
            gray = gray * 255.0

        counts, _ = np.histogram(gray, bins=bins, range=(0.0, 255.0))
        total = counts.sum()
        probabilities = counts / total if total > 0 else counts.astype(np.float64)
        nonzero = probabilities[probabilities > 0]
        entropy = float(-(nonzero * np.log2(nonzero)).sum()) if nonzero.size else 0.0

        return {
            "bins": bins,
            "histogram": [int(c) for c in counts],
            "entropy_bits": round(entropy, 4),
            "mean_intensity": float(gray.mean()),
        }

    @classmethod
    def extract_frame_features(cls, image: np.ndarray, bins: int = 32) -> Dict[str, Any]:
        """Combined stats + histogram feature block for one frame."""
        gray = image if image.ndim == 2 else image[:, :, :3].mean(axis=2)
        features: Dict[str, Any] = {
            "statistical": cls.statistical_features(gray.ravel().tolist()),
            "histogram": cls.histogram_features(image, bins=bins),
        }
        return features

    # ------------------------------------------------------------------ #
    # Time series
    # ------------------------------------------------------------------ #
    @staticmethod
    def timeseries_features(series: Sequence[float]) -> Dict[str, float]:
        """Trend/slope/volatility summary of an ordered series."""
        array = np.asarray(series, dtype=np.float64)
        if array.size == 0:
            return {"count": 0}
        if array.size == 1:
            return {"count": 1, "last": float(array[0]), "mean": float(array[0]),
                    "slope": 0.0, "volatility": 0.0, "trend": "stable"}

        x = np.arange(array.size, dtype=np.float64)
        slope, intercept = np.polyfit(x, array, 1)

        diffs = np.diff(array)
        volatility = float(diffs.std())
        epsilon = max(1e-9, 0.01 * max(1.0, abs(float(array.mean()))))
        if slope > epsilon:
            trend = "rising"
        elif slope < -epsilon:
            trend = "falling"
        else:
            trend = "stable"

        return {
            "count": int(array.size),
            "last": float(array[-1]),
            "mean": float(array.mean()),
            "slope_per_step": float(slope),
            "intercept": float(intercept),
            "volatility": volatility,
            "trend": trend,
        }

    @staticmethod
    def rolling_mean(series: Sequence[float], window: int) -> List[float]:
        """Simple rolling mean; the tail uses the available prefix."""
        array = np.asarray(series, dtype=np.float64)
        if array.size == 0 or window <= 0:
            return []
        result: List[float] = []
        for i in range(array.size):
            start = max(0, i - window + 1)
            result.append(float(array[start:i + 1].mean()))
        return result
