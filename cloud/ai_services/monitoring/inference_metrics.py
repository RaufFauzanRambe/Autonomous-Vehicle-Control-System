"""Thread-safe latency and throughput metrics for the inference pipeline.

The collector is deliberately dependency-free (no Prometheus client):
snapshots are plain dicts that the monitoring stack
(``monitoring/cloud_metrics.py``) ships to the cloud backend.  This keeps
the safety-partition code auditable and unit-testable.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Tuple


class InferenceMetricsCollector:
    """Rolling-window latency stats and stage counters.

    Usage::

        metrics = InferenceMetricsCollector()
        metrics.record_latency("object_detection", 14.2)
        metrics.record_stage_count("object_detection", 7)
        print(metrics.snapshot()["stages"]["object_detection"])
    """

    def __init__(self, max_samples_per_stage: int = 512) -> None:
        self._max_samples = int(max_samples_per_stage)
        self._lock = threading.Lock()
        self._latencies: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self._max_samples))
        self._counters: Dict[str, int] = defaultdict(int)
        self._stage_errors: Dict[str, int] = defaultdict(int)
        self._started_at = time.time()

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #
    def record_latency(self, stage: str, latency_ms: float) -> None:
        """Record one latency sample for *stage* (ms)."""
        if latency_ms < 0:
            return
        with self._lock:
            self._latencies[stage].append(float(latency_ms))

    def record_stage_count(self, stage: str, count: int = 1) -> None:
        """Record that *stage* produced *count* items (frames, obstacles...)."""
        with self._lock:
            self._counters[stage] += int(count)

    def record_stage_error(self, stage: str) -> None:
        """Record a faulted stage execution."""
        with self._lock:
            self._stage_errors[stage] += 1

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def snapshot(self) -> Dict[str, Any]:
        """Point-in-time report of every tracked stage."""
        with self._lock:
            stages = {
                stage: self._stage_stats(list(samples))
                for stage, samples in self._latencies.items()
            }
            counters = dict(self._counters)
            errors = dict(self._stage_errors)
        return {
            "uptime_s": round(time.time() - self._started_at, 1),
            "stages": stages,
            "counters": counters,
            "stage_errors": errors,
        }

    def stage_latency_ms(self, stage: str,
                         percentile: float = 0.95) -> float:
        """Latest p* latency (ms) for *stage*; 0.0 when no samples yet."""
        with self._lock:
            samples = list(self._latencies.get(stage, ()))
        if not samples:
            return 0.0
        return self._percentile(samples, percentile)

    def reset(self) -> None:
        """Clear all samples and counters (used between test runs)."""
        with self._lock:
            self._latencies.clear()
            self._counters.clear()
            self._stage_errors.clear()
            self._started_at = time.time()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _stage_stats(samples: list) -> Dict[str, float]:
        ordered = sorted(samples)
        return {
            "count": len(ordered),
            "mean_ms": round(sum(ordered) / len(ordered), 3),
            "p50_ms": round(InferenceMetricsCollector._percentile(ordered, 0.50), 3),
            "p95_ms": round(InferenceMetricsCollector._percentile(ordered, 0.95), 3),
            "p99_ms": round(InferenceMetricsCollector._percentile(ordered, 0.99), 3),
            "max_ms": round(ordered[-1], 3),
        }

    @staticmethod
    def _percentile(sorted_samples: list, fraction: float) -> float:
        """Linear-interpolated percentile over pre-sorted samples."""
        if not sorted_samples:
            return 0.0
        if len(sorted_samples) == 1:
            return float(sorted_samples[0])
        position = float(np_clip(fraction, 0.0, 1.0)) * (len(sorted_samples) - 1)
        lower = int(position)
        upper = min(lower + 1, len(sorted_samples) - 1)
        weight = position - lower
        return float(sorted_samples[lower] * (1 - weight) + sorted_samples[upper] * weight)


def np_clip(value: float, low: float, high: float) -> float:
    """min/max clamp without importing numpy (keeps this module stdlib-only)."""
    return max(low, min(high, value))
