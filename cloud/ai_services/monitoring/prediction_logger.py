"""Structured JSONL prediction logging.

Every inference result worth auditing (detections, lanes, obstacles,
traffic forecasts) is appended to a rotating JSONL file.  Log lines are
self-describing, compact and PII-scrubbed, so they can be shipped
directly to the fleet analytics pipeline.

Rotation policy: when the active file exceeds ``max_file_bytes``, it is
closed and shifted to ``.1``, ``.2`` ... up to ``max_files`` generations,
then dropped.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Keys that must never reach the analytics pipeline un-redacted.
DEFAULT_REDACT_KEYS = ("driver_id", "plate_number", "vin", "face_crop",
                       "geolocation_exact", "owner_name")

DEFAULT_MAX_LIST_ITEMS = 32


class PredictionLogger:
    """Append-only JSONL logger with rotation and redaction."""

    def __init__(self,
                 log_dir: str,
                 base_name: str = "predictions",
                 max_file_bytes: int = 5 * 1024 * 1024,
                 max_files: int = 8,
                 redact_keys: Optional[tuple] = None) -> None:
        self._log_dir = os.path.abspath(log_dir)
        self._base_name = base_name
        self._max_file_bytes = int(max_file_bytes)
        self._max_files = max(1, int(max_files))
        self._redact_keys = tuple(redact_keys or DEFAULT_REDACT_KEYS)
        os.makedirs(self._log_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._path = os.path.join(self._log_dir, f"{base_name}.jsonl")
        self._total_written = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def path(self) -> str:
        return self._path

    @property
    def total_written(self) -> int:
        return self._total_written

    def log_prediction(self,
                       model: str,
                       prediction: Dict[str, Any],
                       context: Optional[Dict[str, Any]] = None) -> None:
        """Append one sanitized prediction record. Never raises."""
        record = {
            "timestamp": time.time(),
            "model": model,
            "prediction": self.sanitize(prediction),
            "context": self.sanitize(context or {}),
        }
        line = json.dumps(record, separators=(",", ":"), default=str)
        try:
            with self._lock:
                self._rotate_if_needed()
                with open(self._path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                self._total_written += 1
        except OSError as exc:
            logger.error("PredictionLogger: write failed: %s", exc)

    def recent(self, n: int = 20) -> List[Dict[str, Any]]:
        """Read back the newest *n* records (for tests and spot checks)."""
        if not os.path.exists(self._path):
            return []
        with open(self._path, encoding="utf-8") as handle:
            lines = [line for line in handle if line.strip()]
        records = []
        for line in lines[-n:]:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records

    def rotate(self) -> None:
        """Force a rotation now (also exposed for tests)."""
        with self._lock:
            self._rotate_if_needed()

    # ------------------------------------------------------------------ #
    # Sanitization (public static: unit-test target)
    # ------------------------------------------------------------------ #
    def sanitize(self, payload: Any, _depth: int = 0) -> Any:
        """Recursively redact, truncate and stringify a payload."""
        if _depth > 6:
            return "<max-depth>"
        if isinstance(payload, dict):
            clean: Dict[str, Any] = {}
            for key, value in payload.items():
                str_key = str(key)
                if str_key.lower() in self._redact_keys:
                    clean[str_key] = "<redacted>"
                else:
                    clean[str_key] = self.sanitize(value, _depth + 1)
            return clean
        if isinstance(payload, (list, tuple)):
            items = [self.sanitize(item, _depth + 1) for item in payload[:DEFAULT_MAX_LIST_ITEMS]]
            if len(payload) > DEFAULT_MAX_LIST_ITEMS:
                items.append(f"<{len(payload) - DEFAULT_MAX_LIST_ITEMS} more>")
            return items
        if isinstance(payload, (str, int, float, bool)) or payload is None:
            if isinstance(payload, float):
                return round(payload, 5)
            return payload
        return str(payload)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _rotate_if_needed(self) -> None:
        if not os.path.exists(self._path):
            return
        if os.path.getsize(self._path) < self._max_file_bytes:
            return
        # Shift generations: .(n-1) -> .n ... .0 -> .1
        for generation in range(self._max_files - 1, 0, -1):
            src = f"{self._path}.{generation - 1}" if generation > 1 else self._path
            dst = f"{self._path}.{generation}"
            if os.path.exists(src):
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
        logger.info("PredictionLogger: rotated %s", self._path)
