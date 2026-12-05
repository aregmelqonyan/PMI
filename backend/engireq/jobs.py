"""Background ingestion with progress, so large PDFs do not block the request and failures are visible.

Jobs live in memory: a job's progress is lost if the server restarts, but a finished document is stored.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from . import logs
from .pipeline import ingest_pdf

_MAX_JOBS = 200


@dataclass
class Job:
    id: str
    filename: str
    pages_total: int
    status: str = "queued"  # queued, parsing, extracting, saving, done, failed
    pages_done: int = 0
    message: Optional[str] = None
    document: Optional[dict[str, Any]] = None
    duplicate: bool = False
    started: float = field(default_factory=time.monotonic)

    def public(self) -> dict[str, Any]:
        """The job as JSON for the API, with its elapsed time."""
        data = asdict(self)
        data.pop("started")
        data["elapsed_ms"] = int((time.monotonic() - self.started) * 1000)
        return data


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def start(content: bytes, filename: str, pages_total: int) -> Job:
    """Queue an already-checked upload for ingestion in a background thread."""
    job = Job(id=uuid.uuid4().hex, filename=filename, pages_total=pages_total)
    with _lock:
        _jobs[job.id] = job
        for old in list(_jobs)[:-_MAX_JOBS]:
            _jobs.pop(old, None)
    threading.Thread(target=_run, args=(job, content), daemon=True).start()
    return job


def get(job_id: str) -> Optional[Job]:
    """The job with this id, or None when it is unknown (for example after a restart)."""
    with _lock:
        return _jobs.get(job_id)


def _run(job: Job, content: bytes) -> None:
    def progress(stage: str, done: int, total: int) -> None:
        job.status = stage
        if stage == "parsing":
            job.pages_done, job.pages_total = done, total

    try:
        job.document, job.duplicate = ingest_pdf(content, job.filename, progress=progress)
        job.status = "done"
        logs.event(
            "ingest_done",
            job=job.id,
            document_id=job.document["id"],
            pages=job.pages_total,
            duplicate=job.duplicate,
            elapsed_ms=job.public()["elapsed_ms"],
        )
    except ValueError as error:  # parser refusals carry a message meant for the user
        job.status, job.message = "failed", str(error)
        logs.event("ingest_failed", job=job.id, reason="refused")
    except Exception:
        job.status, job.message = "failed", "This PDF could not be read. It may be damaged or use an unsupported structure."
        logs.event("ingest_failed", job=job.id, reason="unreadable")
