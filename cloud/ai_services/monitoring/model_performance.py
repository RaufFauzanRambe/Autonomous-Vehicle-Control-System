"""Model quality tracking: precision/recall and confidence drift.

Records prediction/ground-truth pairs per model, computes detection
metrics with IoU matching, and watches the mean-confidence distribution
for drift — the classic early symptom of domain shift (new road types,
seasonal lighting, sensor ageing).

Ground truth comes from the offline annotation pipeline; this tracker
consumes already-aligned pairs, it does not align them itself.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from ai_services.inference.object_detection_service import ObjectDetectionService


class ModelPerformanceTracker:
    """Per-model quality metrics with rolling confidence baselines."""

    def __init__(self, confidence_window: int = 1000) -> None:
        self._confidence_window = int(confidence_window)
        self._lock = threading.Lock()
        self._confidences: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._confidence_window))
        self._baseline_confidences: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._confidence_window))
        self._matches: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"tp": 0, "fp": 0, "fn": 0})
        self._evaluations: Dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #
    def record_detections(self,
                          model: str,
                          predictions: List[Dict[str, Any]],
                          ground_truth: List[Dict[str, Any]],
                          iou_threshold: float = 0.5) -> Dict[str, int]:
        """Record one evaluation and return its confusion counts.

        Both lists contain entries like
        ``{"label": "car", "bbox": [x, y, w, h]}`` (same shape the
        detection service emits via ``Detection.to_dict``).
        """
        tp, fp, fn = 0, 0, 0
        unmatched_predictions = set(range(len(predictions)))

        for truth in ground_truth:
            best_iou = 0.0
            best_index: Optional[int] = None
            for index in sorted(unmatched_predictions):
                pred = predictions[index]
                if pred.get("label") != truth.get("label"):
                    continue
                iou = ObjectDetectionService.iou(
                    tuple(pred.get("bbox", (0, 0, 0, 0))),
                    tuple(truth.get("bbox", (0, 0, 0, 0))),
                )
                if iou > best_iou:
                    best_iou, best_index = iou, index
            if best_index is not None and best_iou >= iou_threshold:
                tp += 1
                unmatched_predictions.discard(best_index)
            else:
                fn += 1
        fp = len(unmatched_predictions)

        with self._lock:
            self._matches[model]["tp"] += tp
            self._matches[model]["fp"] += fp
            self._matches[model]["fn"] += fn
            self._evaluations[model] += 1
        return {"tp": tp, "fp": fp, "fn": fn}

    def record_confidences(self, model: str, confidences: List[float]) -> None:
        """Feed the rolling confidence window (recent production traffic)."""
        with self._lock:
            for value in confidences:
                if 0.0 <= float(value) <= 1.0:
                    self._confidences[model].append(float(value))

    def snapshot_baseline(self, model: str) -> None:
        """Freeze the current confidence window as the drift baseline.

        The recent window is cleared so subsequent drift is measured
        against post-baseline traffic only.
        """
        with self._lock:
            self._baseline_confidences[model] = deque(
                self._confidences[model], maxlen=self._confidence_window)
            self._confidences[model].clear()

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def metrics(self, model: str) -> Dict[str, Any]:
        """Cumulative precision / recall / F1 for *model*."""
        with self._lock:
            counts = dict(self._matches[model])
            evaluations = self._evaluations[model]
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {
            "model": model,
            "evaluations": evaluations,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    def confidence_drift(self, model: str) -> Optional[float]:
        """Recent mean confidence minus baseline mean confidence.

        Negative drift means the model is getting less confident on
        current traffic — a domain-shift signal.  ``None`` when there is
        no baseline yet.
        """
        with self._lock:
            recent = list(self._confidences[model])
            baseline = list(self._baseline_confidences[model])
        if not baseline or not recent:
            return None
        return round(sum(recent) / len(recent) - sum(baseline) / len(baseline), 4)

    def summary(self) -> Dict[str, Any]:
        """Full report for the monitoring stack / dashboards."""
        with self._lock:
            models = sorted(set(self._matches) | set(self._confidences))
        return {
            model: {
                **self.metrics(model),
                "confidence_drift": self.confidence_drift(model),
                "recent_confidence_mean": self._mean_confidence(model),
            }
            for model in models
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _mean_confidence(self, model: str) -> Optional[float]:
        with self._lock:
            recent = list(self._confidences[model])
        if not recent:
            return None
        return round(sum(recent) / len(recent), 4)
