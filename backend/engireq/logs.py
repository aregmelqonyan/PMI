"""Structured JSON logs (one object per line on stderr).

Only metadata is logged: event names, ids, counts, sizes, durations and status codes. Document text, quotes,
uploaded file contents, request bodies, client addresses and secrets are never logged. ``event`` enforces this
by dropping any field whose name suggests content or a secret and by truncating free strings.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, UTC
from typing import Any

from . import config

LOGGER = logging.getLogger("engireq")
_FORBIDDEN = ("text", "quote", "content", "body", "passage", "key", "token", "secret", "password", "authorization", "ip", "address")
_MAX_STRING = 120


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        """One JSON object per log line."""
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup() -> None:
    """Attach the JSON handler once. The level comes from ENGIREQ_LOG_LEVEL."""
    if any(isinstance(h.formatter, JsonFormatter) for h in LOGGER.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    LOGGER.addHandler(handler)
    LOGGER.setLevel(config.LOG_LEVEL)
    LOGGER.propagate = False


def safe_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Keep only metadata: drop content- or secret-like names, and shorten strings to one short line."""
    kept: dict[str, Any] = {}
    for name, value in fields.items():
        if any(word in name.lower() for word in _FORBIDDEN):
            continue
        if isinstance(value, str):
            value = " ".join(value.split())[:_MAX_STRING]
        elif not isinstance(value, (int, float, bool, type(None))):
            value = str(value)[:_MAX_STRING]
        kept[name] = value
    return kept


def event(name: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log one structured event, for example event("upload_rejected", reason="encrypted", size_bytes=1234)."""
    LOGGER.log(level, name, extra={"fields": safe_fields(fields)})
