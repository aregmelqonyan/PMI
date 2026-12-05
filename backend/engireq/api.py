"""HTTP API. Bound to localhost by the launch scripts, because documents may be restricted (proposal 3.3).

Configuration comes only from environment variables (see config.py and the README). Logs are structured JSON and
contain metadata only (see logs.py).
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import time
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from . import BASELINE_VERSION, __version__, backup, config, evaluate, guard, jobs, llm, logs, splitting, store
from .parse import render_page_png
from .pipeline import UploadRejected, analyze_text, analyze_text_ai, check_upload, ingest_pdf
from .sample import build_sample_pdf
from .schema import AiRunBody, DecisionBody, DocumentPatch, GoldRequirementBody, LabelBody, PlaygroundBody, RecordPatch
from .units import is_canonical_unit, known_canonical_units
from .validate import FLAG_TEXT, validate_record

SAMPLE_NAME = "synthetic-battery-subsystem-spec.pdf"
Method = Literal["b0", "ai"]

# Secrets come from the environment (Render) or from backend/.env, which git ignores.
llm.load_env_file(Path(__file__).resolve().parents[1] / ".env")

logs.setup()
config.check_demo_data_dir(store.DATA_DIR, store.DEFAULT_DATA_DIR)
app = FastAPI(title="EngiReq-AI pilot", version=__version__)
store.init()
_STARTED = time.monotonic()
logs.event("startup", version=__version__, storage=config.storage_mode(), llm_configured=llm.configured())


@app.middleware("http")
async def limit_and_log(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Apply rate limits, then log the request as metadata only (method, route template, status, duration)."""
    started = time.monotonic()
    rule = guard.bucket_for(request.method, request.url.path)
    if rule:
        wait = guard.LIMITER.check(rule[0], guard.client_id(request), rule[1])
        if wait:
            logs.event("rate_limited", bucket=rule[0], method=request.method)
            return JSONResponse(
                {"detail": f"Too many requests. Please wait {wait} seconds and try again."}, status_code=429, headers={"Retry-After": str(wait)}
            )
    try:
        response = await call_next(request)
    except Exception as error:  # the message may quote document text, so only its type is logged
        logs.event("unhandled_error", level=40, method=request.method, error_type=type(error).__name__)
        return JSONResponse({"detail": "Something went wrong on the server. Please try again."}, status_code=500)
    if request.url.path.startswith("/api/"):
        route = getattr(request.scope.get("route"), "path", "unmatched")
        logs.event("request", method=request.method, route=route, status=response.status_code, duration_ms=int((time.monotonic() - started) * 1000))
    return response


def _who(name: Optional[str]) -> str:
    """A reviewer or annotator name, cleaned of control characters."""
    return guard.clean_text(name) or "reviewer"


@app.get("/api/health")
def health() -> JSONResponse:
    """Liveness and readiness: the database answers. Used by the host's health check and the UI's waking-up state."""
    try:
        with store.connection(readonly=True) as db:
            db.execute("SELECT 1").fetchone()
    except Exception:
        return JSONResponse({"status": "error", "version": __version__}, status_code=503)
    return JSONResponse(
        {
            "status": "ok",
            "version": __version__,
            "storage": config.storage_mode(),
            "uptime_s": int(time.monotonic() - _STARTED),
            "demo": config.DEMO,
        }
    )


def _document_or_404(document_id: str) -> dict[str, Any]:
    document = store.get_document(document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document


def _record_or_404(record_id: str) -> dict[str, Any]:
    record = store.get_record(record_id)
    if record is None:
        raise HTTPException(404, "Record not found.")
    return record


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    """Settings the UI needs: method version, tool version, storage mode, limits, units, flags and AI configuration."""
    return {
        "method": BASELINE_VERSION,
        "version": __version__,
        "storage": config.storage_mode(),
        "demo": config.DEMO,
        "limits": {"upload_mb": config.MAX_UPLOAD_MB, "restore_mb": config.MAX_RESTORE_MB},
        "units": known_canonical_units(),
        "flags": FLAG_TEXT,
        "evaluation": {"span_iou_threshold": config.SPAN_IOU_THRESHOLD, "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES},
        "llm": {
            "configured": llm.configured(),
            "model": llm.model_name(),
            "prompt_version": llm.PROMPT_VERSION,
            "max_candidates": llm.MAX_CANDIDATES,
            "decoding": llm.DECODING,
        },
    }


@app.get("/api/documents")
def documents() -> list[dict[str, Any]]:
    """All documents with their review and labeling counts."""
    return store.list_documents()


@app.post("/api/documents", status_code=201)
async def upload(file: UploadFile = File(...), background: bool = False) -> Response:
    """Check and ingest a PDF. With ``background=true`` the reply is a job to poll (202); otherwise the document (201)."""
    content = await file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    filename = guard.clean_filename(file.filename)
    try:
        pages = check_upload(content)
    except UploadRejected as error:
        logs.event("upload_rejected", reason=error.reason, size_bytes=len(content))
        raise HTTPException(error.status, str(error)) from error
    logs.event("upload_accepted", size_bytes=len(content), pages=pages, background=background)
    if background:
        job = jobs.start(content, filename, pages)
        return JSONResponse({"job": job.public()}, status_code=202)
    try:
        document, duplicate = ingest_pdf(content, filename)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(422, "This PDF could not be read.") from error
    return JSONResponse({"document": document, "duplicate": duplicate}, status_code=201)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    """Progress of a background upload: status, pages parsed, and the document or a readable error at the end."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "This upload is no longer known; the server may have restarted. Check the document list.")
    return job.public()


@app.post("/api/documents/sample", status_code=201)
def sample() -> dict[str, Any]:
    """Ingest the built-in synthetic sample document (marked synthetic, never part of a split)."""
    document, duplicate = ingest_pdf(build_sample_pdf(), SAMPLE_NAME, synthetic=True)
    return {"document": document, "duplicate": duplicate}


@app.get("/api/documents/{document_id}")
def document_detail(document_id: str) -> dict[str, Any]:
    """One document with its pages, page reports and counts."""
    return _document_or_404(document_id)


@app.patch("/api/documents/{document_id}")
def patch_document(document_id: str, body: DocumentPatch) -> dict[str, Any]:
    """Change a document's external-use permission, or clear an unlocked split. Splits are set by the manifest only."""
    document = _document_or_404(document_id)
    if body.partition is not None and body.partition != document["partition"]:
        locked = splitting.locked_documents()
        if document_id in locked:
            raise HTTPException(
                409,
                f"This document is {locked[document_id]} in the split manifest, which cannot be changed. "
                "Splits are made with: python -m engireq.split",
            )
        if body.partition != "unassigned":
            raise HTTPException(
                409, "Train, validation and test are assigned by a seeded split manifest, not by hand. " "Use: python -m engireq.split"
            )
        store.set_partition(document_id, body.partition)
    if body.external_ok is not None:
        store.set_external_ok(document_id, body.external_ok)
    return _document_or_404(document_id)


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str) -> Response:
    """Delete a document with its passages, records, labels and change log."""
    _document_or_404(document_id)
    store.delete_document(document_id)
    logs.event("document_deleted", document_id=document_id)
    return Response(status_code=204)


@app.get("/api/documents/{document_id}/pages/{page}.png")
def page_image(document_id: str, page: int) -> Response:
    """One page rendered as PNG for the review screen."""
    _document_or_404(document_id)
    try:
        image = render_page_png(str(store.pdf_path(document_id)), page)
    except IndexError as error:
        raise HTTPException(404, "Page not found.") from error
    return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/documents/{document_id}/passages")
def passages(document_id: str) -> list[dict[str, Any]]:
    """A document's passages with B0 and AI decisions and every annotator's label."""
    _document_or_404(document_id)
    return store.list_passages(document_id)


@app.put("/api/passages/{span_id}/label")
def label(span_id: str, body: LabelBody) -> dict[str, Any]:
    """One annotator's label (role A or B), or the adjudicated decision. Annotators never overwrite each other."""
    updated = store.set_annotation(span_id, body.role, _who(body.reviewer), body.label, guard.clean_text(body.note, 1000))
    if updated is None:
        raise HTTPException(404, "Passage not found.")
    return updated


def _gold_fields(passage: dict[str, Any], body: GoldRequirementBody) -> tuple[int, int, str, list[dict]]:
    """Locate the quote inside the passage and normalize the constraints. Nothing is inferred or repaired."""
    block = store.block_text(passage["document_id"], passage["block_id"])
    quote = body.quote.strip()
    position = block.find(quote, passage["start_char"], passage["end_char"]) if block and quote else -1
    if position == -1:
        raise HTTPException(422, "The quote must be copied exactly from this passage.")
    constraints = []
    for item in body.constraints:
        unit = (item.unit or "").strip() or None
        if unit is not None and not is_canonical_unit(unit):
            raise HTTPException(422, f"Unknown unit '{unit}'. Use one of the listed units or leave it empty.")
        condition = (item.condition or "").strip() or None
        constraints.append(
            {
                "parameter": (item.parameter or "").strip() or None,
                "operator": item.operator,
                "value": item.value,
                "unit": unit,
                "condition": condition,
            }
        )
    return position, position + len(quote), quote, constraints


def _gold_extra(body: GoldRequirementBody) -> dict[str, Any]:
    return {
        "component": (body.component or "").strip() or None,
        "action_or_state": (body.action_or_state or "").strip() or None,
        "modality": body.modality,
    }


@app.get("/api/documents/{document_id}/gold")
def gold(document_id: str) -> list[dict[str, Any]]:
    """Every annotator's gold requirements in a document."""
    _document_or_404(document_id)
    return store.list_gold(document_id)


@app.post("/api/passages/{span_id}/gold", status_code=201)
def add_gold(span_id: str, body: GoldRequirementBody) -> dict[str, Any]:
    """Add one annotator's gold requirement to a passage that annotator labeled as a requirement."""
    passage = store.get_passage(span_id)
    if passage is None:
        raise HTTPException(404, "Passage not found.")
    own = (passage.get("annotations") or {}).get(body.role, {}).get("label")
    if own != "requirement":
        who = "the adjudicated label" if body.role == "adjudicated" else f"annotator {body.role}'s label"
        raise HTTPException(409, f"Set {who} to requirement before marking requirements for it.")
    start, end, quote, constraints = _gold_fields(passage, body)
    return store.insert_gold(passage, start, end, quote, constraints, _who(body.annotator), body.role, _gold_extra(body))


@app.put("/api/gold/{gold_id}")
def edit_gold(gold_id: int, body: GoldRequirementBody) -> dict[str, Any]:
    """Change a gold requirement; it stays with the annotator who made it."""
    current = store.get_gold(gold_id)
    if current is None:
        raise HTTPException(404, "Gold requirement not found.")
    passage = store.get_passage(current["span_id"])
    assert passage is not None  # gold rows are removed together with their passage
    if body.role != current["role"]:
        raise HTTPException(409, "A gold requirement stays with the annotator who made it.")
    start, end, quote, constraints = _gold_fields(passage, body)
    return store.update_gold(gold_id, start, end, quote, constraints, _who(body.annotator), _gold_extra(body))


@app.delete("/api/gold/{gold_id}", status_code=204)
def remove_gold(gold_id: int) -> Response:
    """Delete one gold requirement."""
    if store.get_gold(gold_id) is None:
        raise HTTPException(404, "Gold requirement not found.")
    store.delete_gold(gold_id)
    return Response(status_code=204)


@app.get("/api/documents/{document_id}/records")
def records(document_id: str, method: Method = "b0") -> list[dict[str, Any]]:
    """A document's records for one method (b0 or ai), with current and original values."""
    _document_or_404(document_id)
    return store.list_records(document_id, method)


def _ai_status(document: dict[str, Any], page_from: Optional[int], page_to: Optional[int], config: llm.RunConfig) -> dict[str, Any]:
    """What a run with these settings would send. Computing it sends nothing."""
    status: dict[str, Any] = {
        "configured": llm.configured(),
        "model": llm.model_name(),
        "max_candidates": llm.MAX_CANDIDATES,
        "external_ok": document["external_ok"],
        "candidates": 0,
        "gate": None,
        "refused": None,
        "run": store.latest_run(document["id"]),
    }
    try:
        plan = llm.plan_run(document, page_from, page_to, config)
        status.update(candidates=len(plan["send"]), gate=plan["gate"])
    except llm.ExtractionRefused as error:
        status["refused"] = str(error)
    return status


@app.get("/api/documents/{document_id}/ai")
def ai_status(
    document_id: str,
    page_from: Optional[int] = Query(None, ge=1),
    page_to: Optional[int] = Query(None, ge=1),
    constrained: bool = True,
    context: bool = True,
    gate: Literal["auto", "b2", "b1", "none"] = "auto",
) -> dict[str, Any]:
    """What an AI run with these settings would send, and the latest run. Nothing is sent."""
    return _ai_status(_document_or_404(document_id), page_from, page_to, llm.RunConfig(constrained, context, gate))


@app.post("/api/documents/{document_id}/ai", status_code=202)
def ai_run(document_id: str, body: AiRunBody) -> dict[str, Any]:
    """Start an AI run on a document marked for external use."""
    document = _document_or_404(document_id)
    if body.page_from and body.page_to and body.page_from > body.page_to:
        raise HTTPException(422, "The first page must not be after the last page.")
    config = llm.RunConfig(body.constrained, body.context, body.gate)
    try:
        llm.start_run(document, body.page_from, body.page_to, config)
    except llm.ExtractionRefused as error:
        raise HTTPException(403, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error
    return _ai_status(_document_or_404(document_id), body.page_from, body.page_to, config)


@app.patch("/api/records/{record_id}")
def edit_record(record_id: str, body: RecordPatch) -> dict[str, Any]:
    """Correct a record's fields. The correction is checked again and logged; the original output is kept."""
    current = _record_or_404(record_id)
    data = json.loads(json.dumps(current["record"]))
    before = json.loads(json.dumps(data))
    changes = body.model_dump(exclude_unset=True, exclude={"reviewer", "elapsed_ms"})
    block = store.block_text(current["document_id"], data["evidence"]["block_id"])

    for name, value in changes.items():
        if isinstance(value, str):
            value = value.strip() or None
        data[name] = value

    if "constraints" in changes:
        start, end = data["evidence"]["start_char"], data["evidence"]["end_char"]
        for constraint in data["constraints"]:
            # A constraint added by a reviewer is anchored by finding its quoted words in the evidence.
            if constraint.get("start_char") is None and block is not None:
                position = block.find(constraint["surface_text"], start, end)
                if position != -1:
                    constraint["start_char"] = position
                    constraint["end_char"] = position + len(constraint["surface_text"])

    if data == before:
        return current
    validation = validate_record(data, block)
    # A correction that contradicts the source stays open, so it can never reach an approved export by accident.
    status = "unreviewed" if validation["overall"] == "abstain" else "edited"
    logs.event("review_action", record_id=record_id, action="edit", status=status)
    return store.update_record(record_id, data, validation, status, _who(body.reviewer), "edit", body.elapsed_ms, before, data)


@app.post("/api/records/{record_id}/decision")
def decide(record_id: str, body: DecisionBody) -> dict[str, Any]:
    """Accept, reject or reopen one record. Every decision is made by a person and logged."""
    current = _record_or_404(record_id)
    status: str = body.decision
    action: str = body.decision
    if body.decision == "accepted" and current["record"] != store.get_original(record_id):
        status = "edited"  # accepting a corrected record keeps the fact that it was corrected
    if body.decision == "accepted" and current["validation"]["overall"] == "abstain":
        action = "accepted_with_override"
    logs.event("review_action", record_id=record_id, action=action, status=status)
    return store.update_record(
        record_id,
        current["record"],
        current["validation"],
        status,
        _who(body.reviewer),
        action,
        body.elapsed_ms,
        {"review_status": current["review_status"]},
        {"review_status": status},
        guard.clean_text(body.note, 1000),
    )


@app.post("/api/records/{record_id}/restore")
def restore(record_id: str, reviewer: str = Query("reviewer", max_length=80)) -> dict[str, Any]:
    """Bring back the original output of a record (logged as its own action)."""
    current = _record_or_404(record_id)
    original = store.get_original(record_id)
    block = store.block_text(current["document_id"], original["evidence"]["block_id"])
    logs.event("review_action", record_id=record_id, action="restore_original", status="unreviewed")
    return store.update_record(
        record_id, original, validate_record(original, block), "unreviewed", _who(reviewer), "restore_original", 0, current["record"], original
    )


@app.post("/api/records/{record_id}/undo")
def undo(record_id: str, reviewer: str = Query("reviewer", max_length=80)) -> dict[str, Any]:
    """Undo the last action on a record. The undo is a new change-log entry; no entry is ever removed or rewritten."""
    current = _record_or_404(record_id)
    events = store.history(record_id)
    if not events:
        raise HTTPException(409, "There is nothing to undo for this record.")
    last = events[0]
    if last["action"] == "undo":
        raise HTTPException(409, "The last action was already undone. Make a new decision or correction instead.")
    if last["status_before"] is None:
        raise HTTPException(409, "This action was recorded before undo existed, so it cannot be undone automatically.")
    data = last["before"] if last["action"] in ("edit", "restore_original") else current["record"]
    block = store.block_text(current["document_id"], data["evidence"]["block_id"])
    logs.event("review_action", record_id=record_id, action="undo", status=last["status_before"])
    return store.update_record(
        record_id,
        data,
        validate_record(data, block),
        last["status_before"],
        _who(reviewer),
        "undo",
        0,
        {"review_status": current["review_status"], "record": current["record"]},
        {"review_status": last["status_before"], "record": data},
        f"Undid change-log entry #{last['id']} ({last['action']})",
    )


@app.get("/api/records/{record_id}/history")
def record_history(record_id: str) -> list[dict[str, Any]]:
    """Every review action on one record, newest first."""
    _record_or_404(record_id)
    return store.history(record_id)


ExportScope = Literal["approved", "corrected", "rejected", "reviewed", "all"]
_SCOPES: dict[str, Optional[tuple[str, ...]]] = {
    "approved": ("accepted", "edited"),
    "corrected": ("edited",),
    "rejected": ("rejected",),
    "reviewed": ("accepted", "edited", "rejected"),
    "all": None,
}
_STATUS_NAME = {"edited": "corrected"}  # stored as "edited"; exported as the reviewer sees it
FAILED_MARK = "FAILED - exported on request; the quoted text or a value does not match the source"
_CSV_COLUMNS = [
    "requirement_id",
    "document_id",
    "document_filename",
    "source_sha256",
    "page",
    "section",
    "block_id",
    "start_char",
    "end_char",
    "quoted_text",
    "source_label",
    "requirement_type",
    "component",
    "action_or_state",
    "negated",
    "condition",
    "exception",
    "parameter",
    "operator",
    "value",
    "tolerance",
    "unit",
    "constraint_condition",
    "quality_flags",
    "validation",
    "evidence_check",
    "review_status",
    "reviewer",
    "reviewed_at",
    "method",
    "tool_version",
]
_AUDIT_COLUMNS = [
    "id",
    "at",
    "document_id",
    "record_id",
    "actor",
    "action",
    "status_before",
    "status_after",
    "before",
    "after",
    "elapsed_ms",
    "note",
    "tool_version",
]


def _csv_text(value: Any) -> Any:
    """Source text can start with a formula character, so neutralize it for spreadsheet software."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _evidence_passed(row: dict[str, Any]) -> bool:
    """The deterministic evidence check passed: quote at its offsets, fields and values found in the source."""
    return row["validation"].get("source_alignment_status") == "verified"


def _download(text: str, media_type: str, filename: str, extra: Optional[dict[str, str]] = None) -> PlainTextResponse:
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'.encode("ascii", "ignore").decode(), **(extra or {})}
    return PlainTextResponse(text, media_type=media_type, headers=headers)


@app.get("/api/documents/{document_id}/export")
def export(
    document_id: str, format: Literal["jsonl", "csv"] = "jsonl", scope: ExportScope = "approved", method: Method = "b0", include_failed: bool = False
) -> PlainTextResponse:
    """Reviewed records with their source position, fields, review status, reviewer, time and tool version.

    Records whose evidence check failed are left out unless ``include_failed`` is set, and then each one is marked
    in the ``evidence_check`` field. The number left out is sent in the X-EngiReq-Excluded-Failed header.
    """
    document = _document_or_404(document_id)
    statuses = _SCOPES[scope]
    rows = [r for r in store.list_records(document_id, method) if statuses is None or r["review_status"] in statuses]
    failed = [r for r in rows if not _evidence_passed(r)]
    if not include_failed:
        rows = [r for r in rows if _evidence_passed(r)]
    stem = Path(document["filename"]).stem.replace('"', "")
    name = f"{stem}{'-ai' if method == 'ai' else ''}-{scope}{'-with-failed' if include_failed else ''}.{format}"
    extra = {"X-EngiReq-Excluded-Failed": "0" if include_failed else str(len(failed))}
    logs.event(
        "export", document_id=document_id, scope=scope, format=format, records=len(rows), excluded_failed=int(extra["X-EngiReq-Excluded-Failed"])
    )

    def common(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "document_filename": document["filename"],
            "review_status": _STATUS_NAME.get(row["review_status"], row["review_status"]),
            "reviewer": row["reviewer"],
            "reviewed_at": row["updated_at"],
            "validation": row["validation"]["overall"],
            "evidence_check": "passed" if _evidence_passed(row) else FAILED_MARK,
            "tool_version": __version__,
            **({"data_origin": config.DEMO_LABEL} if config.DEMO else {}),
        }

    if format == "jsonl":
        lines = [json.dumps({**r["record"], **common(r), "checks": r["validation"]["checks"]}, ensure_ascii=False) for r in rows]
        return _download("\n".join(lines) + ("\n" if lines else ""), "application/x-ndjson", name, extra)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        record = row["record"]
        evidence = record["evidence"]
        base = {
            "requirement_id": record["requirement_id"],
            "document_id": record["document_id"],
            "source_sha256": record["source_sha256"],
            "page": evidence["page"],
            "section": _csv_text(evidence["section"]),
            "block_id": evidence["block_id"],
            "start_char": evidence["start_char"],
            "end_char": evidence["end_char"],
            "quoted_text": _csv_text(evidence["quoted_text"]),
            "source_label": _csv_text(record["source_label"]),
            "requirement_type": record["requirement_type"],
            "component": _csv_text(record["component"]),
            "action_or_state": _csv_text(record["action_or_state"]),
            "negated": record["negated"],
            "condition": _csv_text(record["condition"]),
            "exception": _csv_text(record["exception"]),
            "quality_flags": ";".join(record["quality_flags"]),
            "method": record["method"],
            **{k: _csv_text(v) for k, v in common(row).items()},
        }
        for constraint in record["constraints"] or [{}]:
            writer.writerow(
                {
                    **base,
                    "parameter": _csv_text(constraint.get("parameter")),
                    "operator": _csv_text(constraint.get("operator")),
                    "value": constraint.get("value"),
                    "tolerance": constraint.get("tolerance"),
                    "unit": _csv_text(constraint.get("unit")),
                    "constraint_condition": _csv_text(constraint.get("condition")),
                }
            )
    return _download(output.getvalue(), "text/csv", name, extra)


@app.get("/api/documents/{document_id}/audit")
def document_audit(document_id: str) -> list[dict[str, Any]]:
    """The change log of one document, oldest first: every review action with old value, new value, reviewer and time."""
    _document_or_404(document_id)
    return store.audit_log(document_id)


@app.get("/api/audit/export")
def export_audit(format: Literal["jsonl", "csv"] = "jsonl", document_id: Optional[str] = None) -> PlainTextResponse:
    """The change log as a file, for one document or for the whole workspace."""
    if document_id is not None:
        _document_or_404(document_id)
    events = store.audit_log(document_id)
    name = f"engireq-change-log{'-' + document_id if document_id else ''}.{format}"
    logs.event("audit_export", format=format, events=len(events))
    if format == "jsonl":
        lines = [json.dumps({**e, "tool_version": __version__}, ensure_ascii=False) for e in events]
        return _download("\n".join(lines) + ("\n" if lines else ""), "application/x-ndjson", name)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=_AUDIT_COLUMNS)
    writer.writeheader()
    for e in events:
        writer.writerow(
            {
                **{k: _csv_text(e[k]) for k in _AUDIT_COLUMNS if k in e and k not in ("before", "after")},
                "before": json.dumps(e["before"], ensure_ascii=False),
                "after": json.dumps(e["after"], ensure_ascii=False),
                "tool_version": __version__,
            }
        )
    return _download(output.getvalue(), "text/csv", name)


@app.get("/api/backup")
def download_backup() -> FileResponse:
    """The whole workspace (database with every review and the change log, PDFs, split manifests) as one ZIP file."""
    archive = backup.create()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    logs.event("backup_created", size_bytes=archive.stat().st_size)
    return FileResponse(
        archive,
        media_type="application/zip",
        filename=f"engireq-backup-{stamp}.zip",
        background=BackgroundTask(shutil.rmtree, archive.parent, ignore_errors=True),
    )


@app.post("/api/restore")
async def restore_backup(file: UploadFile = File(...)) -> dict[str, Any]:
    """Load a backup ZIP into an empty workspace, for example after the host lost its storage."""
    limit = config.MAX_RESTORE_MB * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix="engireq-upload-") as folder:
        path = Path(folder) / "backup.zip"
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"The backup is larger than the {config.MAX_RESTORE_MB} MB limit.")
                out.write(chunk)
        try:
            info = backup.restore(path)
        except backup.RestoreRefused as error:
            logs.event("restore_refused", size_bytes=size)
            raise HTTPException(409, str(error)) from error
    logs.event("restore_done", documents=info["counts"]["documents"], records=info["counts"]["records"])
    return {"restored": info["counts"], "created_at": info["created_at"], "tool_version": info["tool_version"]}


@app.get("/api/split")
def split_manifest() -> dict[str, Any]:
    """The current split manifest (read only). Splits are created with: python -m engireq.split"""
    return {"manifest": splitting.current(), "versions": len(splitting.manifests())}


@app.get("/api/evaluation")
def get_evaluation(partition: Optional[Literal["all", "train", "validation", "test", "unassigned"]] = "all") -> dict[str, Any]:
    """All metrics, computed from stored gold labels and stored outputs only."""
    return evaluate.evaluation(partition)


@app.post("/api/evaluation/regression")
def regression() -> dict[str, Any]:
    """Run the synthetic regression check of the B0 rules (a behaviour check, not an accuracy result)."""
    return evaluate.run_regression()


@app.post("/api/playground")
def playground(body: PlaygroundBody) -> dict[str, Any]:
    """Run B0 (or the AI, when configured) on typed text. Nothing is stored."""
    if body.method == "b0":
        return analyze_text(body.text)
    if not llm.configured():
        raise HTTPException(503, "No OPENROUTER_API_KEY is configured on the server.")
    try:
        return analyze_text_ai(body.text)
    except llm.ExtractionRefused as error:
        raise HTTPException(403, str(error)) from error
    except Exception as error:
        raise HTTPException(502, f"The AI model call failed: {error}") from error


# In production mode the built frontend is served from here, so only one port is needed.
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        return FileResponse(_DIST / "index.html")
