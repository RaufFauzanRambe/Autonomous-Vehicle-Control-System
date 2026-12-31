"""Data cleaning for raw sensor records: deduplication and sanity gating.

Operates on the wire envelopes consumed from the ``avcs.raw.*`` Kafka topics
(see :mod:`data_pipeline.ingestion`).  Two rules, mirroring the
``pipeline.cleaning`` section of ``cloud_config.yaml``:

* **Deduplication** — records repeating a ``message_id`` within
  ``dedup_window_ms`` (50 ms) are dropped; a re-send after the window is
  treated as a new record (MQTT QoS 1 can redeliver).
* **Minimal sanity** — records whose envelope misses any mandatory field are
  dropped.  Deeper validation (schema, quality, timestamps) belongs to the
  validation tier; the cleaner only guarantees structural minimalism.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

DEDUP_WINDOW_MS = 50  # pipeline.cleaning.dedup_window_ms (cloud_config.yaml)
ENVELOPE_REQUIRED = ("message_id", "vehicle_id", "sensor_id", "sensor_type", "timestamp_ms",
                     "sequence_number", "payload")


@dataclass
class CleaningReport:
    """Counts and per-reason tallies from one :meth:`DataCleaner.clean` pass."""

    records_in: int = 0
    records_out: int = 0
    duplicates_dropped: int = 0
    invalid_dropped: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view (for logging / stats aggregation)."""
        return {"records_in": self.records_in, "records_out": self.records_out,
                "duplicates_dropped": self.duplicates_dropped,
                "invalid_dropped": self.invalid_dropped, "reasons": dict(self.reasons)}


class DataCleaner:
    """Deduplicate by ``message_id`` within the dedup window; drop broken envelopes."""

    def __init__(self, dedup_window_ms: int = DEDUP_WINDOW_MS) -> None:
        self.dedup_window_ms = dedup_window_ms
        self._last_seen: dict[str, int] = {}

    def clean(self, records: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], CleaningReport]:
        """Return ``(kept records, report)`` for one batch of raw records."""
        report = CleaningReport()
        kept: list[dict[str, Any]] = []
        for record in records:
            report.records_in += 1
            missing = [name for name in ENVELOPE_REQUIRED if name not in record]
            if missing:
                report.invalid_dropped += 1
                report.reasons.update({f"missing_envelope_field:{name}": 1 for name in missing})
                continue
            message_id = str(record["message_id"])
            timestamp = int(record["timestamp_ms"])
            previous = self._last_seen.get(message_id)
            if previous is not None and abs(timestamp - previous) <= self.dedup_window_ms:
                report.duplicates_dropped += 1
                report.reasons["duplicate_message_id"] += 1
                continue
            self._last_seen[message_id] = timestamp
            kept.append(dict(record))
            report.records_out += 1
        return kept, report

    def reset(self) -> None:
        """Forget all deduplication state (e.g. between batches)."""
        self._last_seen.clear()
