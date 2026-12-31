"""Multi-sensor timestamp alignment onto a common clock reference.

Aligns standardized records (see
:mod:`data_pipeline.processing.data_preprocessing`) from several sensor
streams onto the timestamps of a reference stream (GPS by default):

* **Nearest-neighbor matching** — a record within ``window_ms`` (20 ms) of
  the reference timestamp is attached as-is (``aligned``).
* **Linear interpolation** — when the nearest record is outside the window
  but bracketing samples exist no further apart than ``max_gap_ms``
  (200 ms), the missing sample is interpolated (numeric fields blended,
  non-numeric fields taken from the nearest sample, ``interpolated: true``).
* Otherwise the sensor is **skipped** for that reference timestamp.

Both thresholds mirror ``pipeline.alignment`` in ``cloud_config.yaml``.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Mapping

WINDOW_MS = 20        # pipeline.alignment.window_ms (cloud_config.yaml)
MAX_GAP_MS = 200      # pipeline.alignment.max_gap_ms (cloud_config.yaml)
DEFAULT_REFERENCE = "gps"


@dataclass
class AlignmentReport:
    """Per-sensor tallies for one :meth:`TimestampAligner.align` pass."""

    reference_sensor: str
    frames: int = 0
    aligned: dict[str, int] = field(default_factory=dict)
    interpolated: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view of the report."""
        return {"reference_sensor": self.reference_sensor, "frames": self.frames,
                "aligned": dict(self.aligned), "interpolated": dict(self.interpolated),
                "skipped": dict(self.skipped)}


class TimestampAligner:
    """Align multi-sensor records to a common clock reference."""

    def __init__(self, window_ms: int = WINDOW_MS, max_gap_ms: int = MAX_GAP_MS,
                 reference_sensor: str = DEFAULT_REFERENCE) -> None:
        self.window_ms = window_ms
        self.max_gap_ms = max_gap_ms
        self.reference_sensor = reference_sensor

    def align(self, records: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], AlignmentReport]:
        """Return ``(aligned frames, report)``.

        Each frame is a dict keyed by ``sensor_type`` plus ``timestamp_ms``
        (the reference timestamp) and ``reference`` (the reference record).
        """
        streams = self._group_by_sensor(records)
        report = AlignmentReport(reference_sensor=self.reference_sensor)
        if not streams:
            return [], report
        reference = (self.reference_sensor if self.reference_sensor in streams
                     else max(streams, key=lambda sensor: len(streams[sensor])))
        report.reference_sensor = reference
        frames: list[dict[str, Any]] = []
        for timestamp, reference_record in streams[reference]:
            frame: dict[str, Any] = {"timestamp_ms": timestamp, "reference": reference_record,
                                     reference: reference_record}
            for sensor, stream in streams.items():
                if sensor == reference:
                    continue
                sample = self._match(timestamp, stream)
                if sample is None:
                    report.skipped[sensor] = report.skipped.get(sensor, 0) + 1
                elif sample.get("interpolated"):
                    report.interpolated[sensor] = report.interpolated.get(sensor, 0) + 1
                else:
                    report.aligned[sensor] = report.aligned.get(sensor, 0) + 1
                frame[sensor] = sample
            frames.append(frame)
            report.frames += 1
        return frames, report

    def _group_by_sensor(self, records: list[Mapping[str, Any]]) -> dict[str, list[tuple[int, dict[str, Any]]]]:
        """Group records by ``sensor_type`` into timestamp-sorted streams."""
        streams: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for record in records:
            timestamp = record.get("timestamp_ms")
            if not isinstance(timestamp, int):
                continue
            sensor = str(record.get("sensor_type", ""))
            streams.setdefault(sensor, []).append((timestamp, dict(record)))
        for stream in streams.values():
            stream.sort(key=lambda item: item[0])
        return streams

    def _match(self, target: int, stream: list[tuple[int, dict[str, Any]]]) -> dict[str, Any] | None:
        """Nearest neighbor within the window, else interpolation, else ``None``."""
        timestamps = [timestamp for timestamp, _record in stream]
        index = bisect.bisect_left(timestamps, target)
        candidates = [i for i in (index - 1, index) if 0 <= i < len(stream)]
        if candidates:
            nearest = min(candidates, key=lambda i: abs(timestamps[i] - target))
            if abs(timestamps[nearest] - target) <= self.window_ms:
                return stream[nearest][1]
        previous, following = index - 1, index
        if 0 <= previous < len(stream) and 0 <= following < len(stream):
            if timestamps[following] - timestamps[previous] <= self.max_gap_ms:
                return self._interpolate(stream[previous], stream[following], target)
        return None

    def _interpolate(self, before: tuple[int, dict[str, Any]], after: tuple[int, dict[str, Any]],
                     target: int) -> dict[str, Any]:
        """Linearly interpolate a missing sample between two bracketing records."""
        t0, first = before
        t1, second = after
        weight = (target - t0) / (t1 - t0) if t1 > t0 else 0.0
        sample = dict(first)
        for key, value in first.items():
            other = second.get(key)
            if (isinstance(value, (int, float)) and isinstance(other, (int, float))
                    and not isinstance(value, bool) and not isinstance(other, bool)):
                sample[key] = value + (other - value) * weight
        sample["timestamp_ms"] = target
        sample["interpolated"] = True
        return sample
