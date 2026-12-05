"""End-to-end flow: PDF → blocks → passages → records → validation → storage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional
from collections.abc import Callable

import pymupdf as fitz

from . import BASELINE_VERSION, config, store
from .baseline import extract
from .parse import parse_pdf, text_block
from .validate import validate_record


class UploadRejected(ValueError):
    """An upload that cannot be processed, with the HTTP status and a message for the user."""

    def __init__(self, status: int, message: str, reason: str):
        super().__init__(message)
        self.status = status
        self.reason = reason  # a short machine-readable reason for logs


def check_upload(content: bytes) -> int:
    """Refuse files that are too large, empty, not PDFs, damaged or password protected. Returns the page count.

    Only the file's structure is inspected here; nothing is extracted and nothing is stored.
    """
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) > limit:
        raise UploadRejected(413, f"The file is {len(content) / 1048576:.1f} MB; the limit is {config.MAX_UPLOAD_MB} MB.", "too_large")
    if not content:
        raise UploadRejected(422, "The file is empty.", "empty")
    if not content.startswith(b"%PDF-"):
        raise UploadRejected(415, "This is not a PDF file. Only PDF files are supported.", "not_pdf")
    try:
        with fitz.open(stream=content, filetype="pdf") as doc:
            if doc.needs_pass or doc.is_encrypted:
                raise UploadRejected(422, "This PDF is password protected. Remove the protection and upload it again.", "encrypted")
            pages = doc.page_count
    except UploadRejected:
        raise
    except Exception as error:
        raise UploadRejected(422, "This PDF is damaged and cannot be opened.", "damaged") from error
    if pages == 0:
        raise UploadRejected(422, "This PDF has no pages.", "no_pages")
    return pages


Progress = Callable[[str, int, int], None]  # (stage, done, total)


def ingest_pdf(content: bytes, filename: str, synthetic: bool = False, progress: Optional[Progress] = None) -> tuple[dict[str, Any], bool]:
    """Process and store a PDF. Returns (document, already_existed). Copies are never counted twice.

    ``progress`` receives ("parsing", page, pages) after each page and ("saving", 1, 1) before storage.
    """
    sha256 = hashlib.sha256(content).hexdigest()
    existing = store.find_by_hash(sha256)
    if existing:
        return existing, True

    document_id = f"doc_{sha256[:10]}"
    path = store.pdf_path(document_id)
    path.write_bytes(content)
    try:
        parsed = parse_pdf(str(path), (lambda done, total: progress("parsing", done, total)) if progress else None)
        texts = {b.block_id: b.text for b in parsed.blocks}
        passages, records = extract(parsed.blocks, document_id, sha256)
        if progress:
            progress("extracting", 1, 1)
        validated = []
        for record in records:
            data = record.model_dump()
            validated.append({"record": data, "validation": validate_record(data, texts[record.evidence.block_id])})
        store.insert_document(
            {
                "id": document_id,
                "filename": Path(filename).name[:200] or "document.pdf",
                "sha256": sha256,
                "method": BASELINE_VERSION,
                "synthetic": synthetic,
                "pages": parsed.pages,
                "warnings": parsed.warnings,
                "page_reports": parsed.page_reports,
            },
            list(texts.items()),
            [p.model_dump() for p in passages],
            validated,
        )
        if progress:
            progress("saving", 1, 1)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    document = store.get_document(document_id)
    assert document is not None
    return document, False


def analyze_text(text: str) -> dict[str, Any]:
    """Run the same extractor and validator on typed text. Nothing is stored."""
    block = text_block(" ".join(text.split()))
    passages, records = extract([block], "playground", "0" * 64)
    return {
        "source": block.text,
        "passages": [p.model_dump() for p in passages],
        "records": [{"record": r.model_dump(), "validation": validate_record(r.model_dump(), block.text)} for r in records],
    }


def analyze_text_ai(text: str) -> dict[str, Any]:
    """Typed text through B3 (constrained output, context window) and the full validator. Nothing is stored."""
    from . import llm

    block = text_block(" ".join(text.split()))
    passages = [{**p.model_dump(), "document_id": "playground"} for p in extract([block], "playground", "0" * 64)[0]]
    decisions, records = llm.analyze_text(passages, block.text)
    if passages and all(d[1] == "error" for d in decisions):
        raise RuntimeError("Every call to the provider failed.")
    by_span = {d[0]: d for d in decisions}
    for passage in passages:
        _, status, is_requirement, modality, reason = by_span[passage["span_id"]]
        passage.update(detected=bool(is_requirement), modality=modality or "informational", reason=reason)
    return {"source": block.text, "passages": passages, "records": records}
