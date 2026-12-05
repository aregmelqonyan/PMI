"""Request limits and input sanitization for the HTTP API."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import defaultdict, deque
from typing import Optional

from starlette.requests import Request

from . import config


class RateLimiter:
    """Sliding one-minute window per (bucket, client). In memory: limits reset when the server restarts."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, bucket: str, client: str, limit: int, window: float = 60.0) -> Optional[int]:
        """None when allowed (and counted), otherwise the seconds to wait."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[(bucket, client)]
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(window - (now - hits[0])) + 1)
            hits.append(now)
            return None

    def reset(self) -> None:
        """Forget every counted request (used by tests)."""
        with self._lock:
            self._hits.clear()


LIMITER = RateLimiter()


def client_id(request: Request) -> str:
    """The client's address, used only as an in-memory rate-limit key and never logged."""
    if config.TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def bucket_for(method: str, path: str) -> Optional[tuple[str, int]]:
    """Which limit applies to a request: (bucket name, requests per minute), or None for static files."""
    if not path.startswith("/api/") or path == "/api/health":
        return None
    if method == "POST" and (path in ("/api/documents", "/api/documents/sample", "/api/restore")):
        return "upload", config.UPLOADS_PER_MINUTE
    if method == "POST" and (path.endswith("/ai") or path == "/api/playground"):
        return "ai", config.AI_RUNS_PER_MINUTE if path.endswith("/ai") else config.REQUESTS_PER_MINUTE
    return "requests", config.REQUESTS_PER_MINUTE


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")


def clean_text(value: Optional[str], max_length: int = 80) -> Optional[str]:
    """A short free-text value (reviewer name, note): no control or bidirectional characters, one line, trimmed."""
    if value is None:
        return None
    cleaned = " ".join(_CONTROL.sub(" ", unicodedata.normalize("NFC", value)).split())[:max_length]
    return cleaned or None


def clean_filename(name: Optional[str]) -> str:
    """A safe display name for an uploaded file: no path, no control or reserved characters, at most 200 characters."""
    base = re.split(r"[\\\\/]", name or "")[-1]
    base = _CONTROL.sub("", unicodedata.normalize("NFC", base))
    base = re.sub(r'[<>:"|?*]', "_", base)
    base = " ".join(base.split()).strip(" .")[:200]
    return base or "document.pdf"
