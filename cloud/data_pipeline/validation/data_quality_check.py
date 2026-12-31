"""Data quality scoring: completeness, freshness, range coverage → verdict.

Scores one batch of records from a single sensor stream (standardized or raw
envelope records) with three components:

* **completeness** — observed message count vs. the count expected from the
  sensor's nominal rate over the observed time span (gap fraction);
* **freshness** — age of the newest message vs. ``now_ms`` (1.0 when fresh,
  decaying linearly to 0 at ``freshness_max_age_ms``);
* **range coverage** — fraction of numeric values (latitude, longitude,
  speed, HDOP, radar range/range-rate) inside the physical operating range.

The weighted score maps to **PASS** (≥ 0.85) / **WARN** (≥ 0.70) / **FAIL**,
mirroring ``pipeline.quality`` in ``cloud_config.yaml``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

PASS_THRESHOLD = 0.85   # pipeline.quality.pass_threshold (cloud_config.yaml)
WARN_THRESHOLD = 0.70   # pipeline.quality.warn_threshold
DEFAULT_RATES_HZ = {"camera": 30.0, "lidar": 10.0, "radar": 15.0, "gps": 1.0}
FRESHNESS_MAX_AGE_MS = 1000
_RANGE_BOUNDS = {"latitude": (-90.0, 90.0), "longitude": (-180.0, 180.0),
                 "speed_mps": (-60.0, 60.0), "hdop": (0.0, 20.0),
                 "range_m": (0.0, 250.0), "range_rate_mps": (-75.0, 75.0)}
_WEIGHTS = {"completeness": 0.4, "freshness": 0.4, "range_coverage": 0.2}


@dataclass
class QualityReport:
    """Component scores, overall score and verdict for one sensor batch."""

    sensor_type: str
    completeness: float
    freshness: float
    range_coverage: float
    score: float
    verdict: str
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view of the report."""
        return {"sensor_type": self.sensor_type, "completeness": self.completeness,
                "freshness": self.freshness, "range_coverage": self.range_coverage,
                "score": self.score, "verdict": self.verdict, "details": self.details}


class DataQualityChecker:
    """Compute per-sensor quality scores and PASS/WARN/FAIL verdicts."""

    def __init__(self, pass_threshold: float = PASS_THRESHOLD,
                 warn_threshold: float = WARN_THRESHOLD,
                 expected_rates_hz: Mapping[str, float] = DEFAULT_RATES_HZ,
                 freshness_max_age_ms: int = FRESHNESS_MAX_AGE_MS) -> None:
        self.pass_threshold = pass_threshold
        self.warn_threshold = warn_threshold
        self.expected_rates_hz = dict(expected_rates_hz)
        self.freshness_max_age_ms = freshness_max_age_ms

    def evaluate(self, records: Iterable[Mapping[str, Any]], sensor_type: str | None = None,
                 now_ms: int | None = None) -> QualityReport:
        """Evaluate one batch of records from a single sensor stream."""
        records_list = list(records)
        if sensor_type is None and records_list:
            sensor_type = str(records_list[0].get("sensor_type", "unknown"))
        sensor_type = sensor_type or "unknown"
        timestamps = [int(record["timestamp_ms"]) for record in records_list
                      if isinstance(record.get("timestamp_ms"), int)]
        now = now_ms if now_ms is not None else int(time.time() * 1000)
        completeness = self._completeness(sensor_type, timestamps)
        freshness = self._freshness(timestamps, now)
        coverage, checked = self._range_coverage(records_list)
        score = round(sum(_WEIGHTS[name] * value for name, value in
                          (("completeness", completeness), ("freshness", freshness),
                           ("range_coverage", coverage))), 4)
        return QualityReport(sensor_type=sensor_type, completeness=round(completeness, 4),
                              freshness=round(freshness, 4), range_coverage=round(coverage, 4),
                              score=score, verdict=self.verdict_for(score),
                              details={"records": len(records_list),
                                       "timespan_ms": (max(timestamps) - min(timestamps))
                                       if timestamps else 0,
                                       "values_range_checked": checked})

    def verdict_for(self, score: float) -> str:
        """PASS / WARN / FAIL for a score under the configured thresholds."""
        if score >= self.pass_threshold:
            return "PASS"
        if score >= self.warn_threshold:
            return "WARN"
        return "FAIL"

    def _completeness(self, sensor_type: str, timestamps: list[int]) -> float:
        """Observed vs. expected message count over the observed span."""
        if not timestamps:
            return 0.0
        rate_hz = self.expected_rates_hz.get(sensor_type)
        if rate_hz is None or rate_hz <= 0:
            return 1.0  # unknown nominal rate: nothing to compare against
        span_s = (max(timestamps) - min(timestamps)) / 1000.0
        expected = max(1, int(rate_hz * span_s))
        return min(1.0, len(timestamps) / expected)

    def _freshness(self, timestamps: list[int], now_ms: int) -> float:
        """1.0 when the newest timestamp is current, decaying to 0 at the max age."""
        if not timestamps:
            return 0.0
        age_ms = now_ms - max(timestamps)
        return max(0.0, 1.0 - age_ms / self.freshness_max_age_ms)

    def _range_coverage(self, records: list[Mapping[str, Any]]) -> tuple[float, int]:
        """Fraction of numeric channel values inside the physical range."""
        in_range = 0
        checked = 0
        for record in records:
            payload = record.get("payload", record)
            values: Mapping[str, Any] = payload if isinstance(payload, Mapping) else record
            for key, (low, high) in _RANGE_BOUNDS.items():
                value = values.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    checked += 1
                    if low <= float(value) <= high:
                        in_range += 1
        if checked == 0:
            return 1.0, 0
        return in_range / checked, checked
