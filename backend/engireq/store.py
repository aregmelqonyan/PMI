"""SQLite persistence. Original model output and every human change are kept, never overwritten."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

from collections.abc import Iterator

from . import config

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = Path(os.environ.get("ENGIREQ_DATA_DIR") or DEFAULT_DATA_DIR)
PDF_DIR = DATA_DIR / "pdfs"
DB_PATH = DATA_DIR / "engireq.sqlite3"

METHODS = ("b0", "ai")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, uploaded_at TEXT NOT NULL,
    method TEXT NOT NULL, partition TEXT NOT NULL DEFAULT 'unassigned', synthetic INTEGER NOT NULL DEFAULT 0,
    pages TEXT NOT NULL, warnings TEXT NOT NULL, external_ok INTEGER NOT NULL DEFAULT 0, page_reports TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS blocks (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, block_id TEXT NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (document_id, block_id)
);
CREATE TABLE IF NOT EXISTS passages (
    span_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, ordinal INTEGER NOT NULL,
    data TEXT NOT NULL, gold_label TEXT, labeled_by TEXT, labeled_at TEXT
);
CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, ordinal INTEGER NOT NULL,
    data TEXT NOT NULL, original TEXT NOT NULL, validation TEXT NOT NULL, original_overall TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'unreviewed', reviewer TEXT, elapsed_ms INTEGER NOT NULL DEFAULT 0, updated_at TEXT,
    method TEXT NOT NULL DEFAULT 'b0'
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT NOT NULL, document_id TEXT NOT NULL, at TEXT NOT NULL,
    actor TEXT NOT NULL, action TEXT NOT NULL, before TEXT, after TEXT, elapsed_ms INTEGER NOT NULL DEFAULT 0, note TEXT,
    status_before TEXT, status_after TEXT
);
CREATE TABLE IF NOT EXISTS llm_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model TEXT NOT NULL, prompt_version TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
    page_from INTEGER, page_to INTEGER, candidates INTEGER NOT NULL DEFAULT 0, batches INTEGER NOT NULL DEFAULT 0,
    batches_done INTEGER NOT NULL DEFAULT 0, batches_failed INTEGER NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0, cost REAL NOT NULL DEFAULT 0, elapsed_ms INTEGER NOT NULL DEFAULT 0,
    records INTEGER NOT NULL DEFAULT 0, error TEXT, config TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, document_id TEXT NOT NULL, span_id TEXT NOT NULL, at TEXT NOT NULL,
    model TEXT NOT NULL, prompt_version TEXT NOT NULL, settings TEXT NOT NULL, status TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0, cost REAL NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0, response TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id, span_id);
CREATE TABLE IF NOT EXISTS llm_passages (
    span_id TEXT PRIMARY KEY REFERENCES passages(span_id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, run_id INTEGER NOT NULL,
    status TEXT NOT NULL, is_requirement INTEGER, modality TEXT, reason TEXT
);
CREATE TABLE IF NOT EXISTS gold_requirements (
    id INTEGER PRIMARY KEY AUTOINCREMENT, span_id TEXT NOT NULL REFERENCES passages(span_id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE, block_id TEXT NOT NULL,
    start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, quoted_text TEXT NOT NULL, constraints TEXT NOT NULL,
    annotator TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'A',
    component TEXT, action_or_state TEXT, modality TEXT
);
CREATE INDEX IF NOT EXISTS idx_gold_doc ON gold_requirements(document_id, span_id);
CREATE TABLE IF NOT EXISTS passage_annotations (
    span_id TEXT NOT NULL REFERENCES passages(span_id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    role TEXT NOT NULL, annotator TEXT NOT NULL, label TEXT NOT NULL, note TEXT, at TEXT NOT NULL,
    PRIMARY KEY (span_id, role)
);
CREATE INDEX IF NOT EXISTS idx_passages_doc ON passages(document_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_records_doc ON records(document_id, method, ordinal);
CREATE INDEX IF NOT EXISTS idx_audit_record ON audit(record_id, id);
"""


def now() -> str:
    """The current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def init() -> None:
    """Create or update the database schema and mark interrupted AI runs. Safe to run on every start."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with connection() as db:
        columns = {row["name"] for row in db.execute("PRAGMA table_info(records)")}
        if columns and "method" not in columns:  # databases created before AI extraction existed
            db.execute("ALTER TABLE records ADD COLUMN method TEXT NOT NULL DEFAULT 'b0'")
        db.executescript(_SCHEMA)
        # Columns added after the first release; existing rows get the safe default (documents: not shareable).
        for table, column, definition in (
            ("documents", "external_ok", "INTEGER NOT NULL DEFAULT 0"),
            ("llm_runs", "config", "TEXT NOT NULL DEFAULT '{}'"),
            ("gold_requirements", "role", "TEXT NOT NULL DEFAULT 'A'"),
            ("gold_requirements", "component", "TEXT"),
            ("gold_requirements", "action_or_state", "TEXT"),
            ("gold_requirements", "modality", "TEXT"),
            ("documents", "page_reports", "TEXT NOT NULL DEFAULT '[]'"),
            ("audit", "status_before", "TEXT"),
            ("audit", "status_after", "TEXT"),
        ):
            if column not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        if db.execute("PRAGMA user_version").fetchone()[0] < 2:
            # One-time migration to two-annotator gold and train/validation/test splits:
            # existing single labels become annotator A's; the old "dev" partition is cleared so a split manifest assigns it.
            db.execute(
                "INSERT OR IGNORE INTO passage_annotations (span_id, document_id, role, annotator, label, at) "
                "SELECT span_id, document_id, 'A', COALESCE(labeled_by, 'reviewer'), gold_label, COALESCE(labeled_at, ?) "
                "FROM passages WHERE gold_label IS NOT NULL",
                (now(),),
            )
            db.execute("UPDATE passages SET labeled_by = 'single:A' WHERE gold_label IS NOT NULL")
            db.execute("UPDATE documents SET partition = 'unassigned' WHERE partition = 'dev'")
            db.execute("PRAGMA user_version = 2")
        # A run cannot survive a server restart, so it is not left looking active.
        db.execute("UPDATE llm_runs SET status = 'interrupted', finished_at = ? WHERE status = 'running'", (now(),))


@contextmanager
def connection(readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """A connection that commits on success. ``readonly`` opens SQLite in read-only mode, so no write can happen."""
    if readonly:
        db = sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    else:
        db = sqlite3.connect(DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def pdf_path(document_id: str) -> Path:
    """Where a document's PDF is stored."""
    return PDF_DIR / f"{document_id}.pdf"


def _counts(db: sqlite3.Connection, document_id: str, method: str) -> dict[str, int]:
    row = db.execute(
        """SELECT COUNT(*) total,
                  COALESCE(SUM(review_status != 'unreviewed'), 0) reviewed,
                  COALESCE(SUM(review_status = 'accepted'), 0) accepted,
                  COALESCE(SUM(review_status = 'edited'), 0) edited,
                  COALESCE(SUM(review_status = 'rejected'), 0) rejected
           FROM records WHERE document_id = ? AND method = ?""",
        (document_id, method),
    ).fetchone()
    return dict(row)


def _document_row(row: sqlite3.Row, db: sqlite3.Connection) -> dict[str, Any]:
    page_reports = json.loads(row["page_reports"]) if "page_reports" in row.keys() else []
    passages = db.execute(
        "SELECT COUNT(*) total, COALESCE(SUM(gold_label IS NOT NULL), 0) labeled FROM passages WHERE document_id = ?",
        (row["id"],),
    ).fetchone()
    return {
        "id": row["id"],
        "filename": row["filename"],
        "sha256": row["sha256"],
        "uploaded_at": row["uploaded_at"],
        "method": row["method"],
        "partition": row["partition"],
        "synthetic": bool(row["synthetic"]),
        "external_ok": bool(row["external_ok"]) if "external_ok" in row.keys() else False,
        "pages": json.loads(row["pages"]),
        "warnings": json.loads(row["warnings"]),
        "page_count": len(json.loads(row["pages"])),
        "page_reports": page_reports,
        "scanned_pages": [r["page"] for r in page_reports if r["status"] == "not_processed_scanned"],
        "records": _counts(db, row["id"], "b0"),
        "ai_records": _counts(db, row["id"], "ai"),
        "passages": dict(passages),
    }


def find_by_hash(sha256: str) -> Optional[dict[str, Any]]:
    """The document with this file SHA-256, or None."""
    with connection() as db:
        row = db.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return _document_row(row, db) if row else None


def list_documents() -> list[dict[str, Any]]:
    """All documents, newest first."""
    with connection() as db:
        rows = db.execute("SELECT * FROM documents ORDER BY uploaded_at DESC, id").fetchall()
        return [_document_row(r, db) for r in rows]


def get_document(document_id: str) -> Optional[dict[str, Any]]:
    """One document, or None."""
    with connection() as db:
        row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return _document_row(row, db) if row else None


def _record_rows(document_id: str, method: str, records: list[dict], first_ordinal: int = 0) -> list[tuple]:
    return [
        (
            r["record"]["requirement_id"],
            document_id,
            first_ordinal + i,
            json.dumps(r["record"], ensure_ascii=False),
            json.dumps(r["record"], ensure_ascii=False),
            json.dumps(r["validation"], ensure_ascii=False),
            r["validation"]["overall"],
            method,
        )
        for i, r in enumerate(records)
    ]


_INSERT_RECORD = "INSERT INTO records (id, document_id, ordinal, data, original, validation, original_overall, method) VALUES (?,?,?,?,?,?,?,?)"


def insert_document(document: dict[str, Any], blocks: list[tuple[str, str]], passages: list[dict], records: list[dict]) -> None:
    """Store a parsed document with its blocks, passages, page reports and B0 records."""
    with connection() as db:
        db.execute(
            "INSERT INTO documents (id, filename, sha256, uploaded_at, method, synthetic, pages, warnings, page_reports) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                document["id"],
                document["filename"],
                document["sha256"],
                now(),
                document["method"],
                int(document["synthetic"]),
                json.dumps(document["pages"]),
                json.dumps(document["warnings"]),
                json.dumps(document.get("page_reports", [])),
            ),
        )
        db.executemany("INSERT INTO blocks VALUES (?,?,?)", [(document["id"], b, t) for b, t in blocks])
        db.executemany(
            "INSERT INTO passages (span_id, document_id, ordinal, data) VALUES (?,?,?,?)",
            [(p["span_id"], document["id"], i, json.dumps(p, ensure_ascii=False)) for i, p in enumerate(passages)],
        )
        db.executemany(_INSERT_RECORD, _record_rows(document["id"], "b0", records))


def set_partition(document_id: str, partition: str) -> None:
    """Set a document's partition (only the split manifest assigns train, validation or test)."""
    with connection() as db:
        db.execute("UPDATE documents SET partition = ? WHERE id = ?", (partition, document_id))


def set_external_ok(document_id: str, allowed: bool) -> None:
    """Whether passage text of this document may be sent to an external AI provider. Off by default."""
    with connection() as db:
        db.execute("UPDATE documents SET external_ok = ? WHERE id = ?", (int(allowed), document_id))


def delete_document(document_id: str) -> None:
    """Delete a document, everything derived from it, its change log and its PDF."""
    with connection() as db:
        db.execute("DELETE FROM audit WHERE document_id = ?", (document_id,))
        db.execute("DELETE FROM llm_calls WHERE document_id = ?", (document_id,))
        db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    pdf_path(document_id).unlink(missing_ok=True)


def _passage(row: sqlite3.Row) -> dict[str, Any]:
    data = {**json.loads(row["data"]), "gold_label": row["gold_label"], "labeled_by": row["labeled_by"], "ai": None}
    if "ai_status" in row.keys() and row["ai_status"] is not None:
        data["ai"] = {
            "status": row["ai_status"],
            "is_requirement": None if row["ai_is_requirement"] is None else bool(row["ai_is_requirement"]),
            "modality": row["ai_modality"],
            "reason": row["ai_reason"],
        }
    return data


_PASSAGE_SELECT = """SELECT p.*, l.status ai_status, l.is_requirement ai_is_requirement, l.modality ai_modality, l.reason ai_reason
                     FROM passages p LEFT JOIN llm_passages l ON l.span_id = p.span_id"""


def _annotations(db: sqlite3.Connection, where: str, args: tuple) -> dict[str, dict[str, dict[str, Any]]]:
    """span_id -> role -> {label, annotator, note, at}."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'passage_annotations'").fetchone():
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in db.execute(f"SELECT a.* FROM passage_annotations a {where}", args):
        out.setdefault(r["span_id"], {})[r["role"]] = {"label": r["label"], "annotator": r["annotator"], "note": r["note"], "at": r["at"]}
    return out


def _with_annotations(passage: dict[str, Any], annotations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from .annotation import final_label

    roles = annotations.get(passage["span_id"], {})
    _, status = final_label({role: a["label"] for role, a in roles.items()})
    return {**passage, "annotations": roles, "label_status": status}


def list_passages(document_id: str) -> list[dict[str, Any]]:
    """A document's passages in reading order, with annotations."""
    with connection() as db:
        rows = db.execute(f"{_PASSAGE_SELECT} WHERE p.document_id = ? ORDER BY p.ordinal", (document_id,)).fetchall()
        annotations = _annotations(db, "WHERE a.document_id = ?", (document_id,))
        return [_with_annotations(_passage(r), annotations) for r in rows]


def get_passage(span_id: str) -> Optional[dict[str, Any]]:
    """One passage with its annotations, or None."""
    with connection() as db:
        row = db.execute(f"{_PASSAGE_SELECT} WHERE p.span_id = ?", (span_id,)).fetchone()
        if row is None:
            return None
        return {**_with_annotations(_passage(row), _annotations(db, "WHERE a.span_id = ?", (span_id,))), "document_id": row["document_id"]}


def set_annotation(span_id: str, role: str, annotator: str, label: Optional[str], note: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Store (or clear, with label None) one annotator's label, then recompute the passage's final gold label.

    Annotators A and B are stored separately and never overwrite each other; "adjudicated" is the third slot.
    """
    from .annotation import final_label

    with connection() as db:
        row = db.execute("SELECT document_id FROM passages WHERE span_id = ?", (span_id,)).fetchone()
        if row is None:
            return None
        if label is None:
            db.execute("DELETE FROM passage_annotations WHERE span_id = ? AND role = ?", (span_id, role))
        else:
            db.execute(
                "INSERT INTO passage_annotations (span_id, document_id, role, annotator, label, note, at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(span_id, role) DO UPDATE SET annotator = excluded.annotator, label = excluded.label, "
                "note = excluded.note, at = excluded.at",
                (span_id, row["document_id"], role, annotator, label, note, now()),
            )
        roles = {r["role"]: r["label"] for r in db.execute("SELECT role, label FROM passage_annotations WHERE span_id = ?", (span_id,))}
        final, status = final_label(roles)
        db.execute(
            "UPDATE passages SET gold_label = ?, labeled_by = ?, labeled_at = ? WHERE span_id = ?",
            (final, status if final else None, now() if final else None, span_id),
        )
    return get_passage(span_id)


def set_label(span_id: str, label: Optional[str], reviewer: str) -> Optional[dict[str, Any]]:
    """Annotator A's label (the single-annotator workflow)."""
    return set_annotation(span_id, "A", reviewer, label)


def _record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "record": json.loads(row["data"]),
        "validation": json.loads(row["validation"]),
        "review_status": row["review_status"],
        "reviewer": row["reviewer"],
        "elapsed_ms": row["elapsed_ms"],
        "updated_at": row["updated_at"],
        "original_overall": row["original_overall"],
        "document_id": row["document_id"],
        "id": row["id"],
        "method": row["method"],
        # The output exactly as the method produced it; reviews never change it.
        "original_record": json.loads(row["original"]) if "original" in row.keys() else None,
    }


def list_records(document_id: str, method: str = "b0") -> list[dict[str, Any]]:
    """A document's records for one method, in order."""
    with connection() as db:
        rows = db.execute("SELECT * FROM records WHERE document_id = ? AND method = ? ORDER BY ordinal", (document_id, method)).fetchall()
        return [_record(r) for r in rows]


def get_record(record_id: str) -> Optional[dict[str, Any]]:
    """One record, or None."""
    with connection() as db:
        row = db.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        return _record(row) if row else None


def get_original(record_id: str) -> Optional[dict[str, Any]]:
    """A record's original output, never changed by review."""
    with connection() as db:
        row = db.execute("SELECT original FROM records WHERE id = ?", (record_id,)).fetchone()
        return json.loads(row["original"]) if row else None


def block_text(document_id: str, block_id: str) -> Optional[str]:
    """The text of one block, or None."""
    with connection() as db:
        row = db.execute("SELECT text FROM blocks WHERE document_id = ? AND block_id = ?", (document_id, block_id)).fetchone()
        return row["text"] if row else None


def block_texts(document_id: str) -> dict[str, str]:
    """Every block text of a document."""
    with connection() as db:
        return {r["block_id"]: r["text"] for r in db.execute("SELECT block_id, text FROM blocks WHERE document_id = ?", (document_id,))}


def update_record(
    record_id: str,
    data: dict,
    validation: dict,
    status: str,
    actor: str,
    action: str,
    elapsed_ms: int,
    before: Any,
    after: Any,
    note: Optional[str] = None,
) -> dict[str, Any]:
    """Change a record and append one audit entry (old value, new value, statuses, reviewer, time). Nothing is overwritten
    in the log: every action, including an undo, is a new entry, and the original output stays in its own column."""
    stamp = now()
    with connection() as db:
        previous = db.execute("SELECT document_id, review_status FROM records WHERE id = ?", (record_id,)).fetchone()
        db.execute(
            "UPDATE records SET data = ?, validation = ?, review_status = ?, reviewer = ?, elapsed_ms = elapsed_ms + ?, updated_at = ? WHERE id = ?",
            (json.dumps(data, ensure_ascii=False), json.dumps(validation, ensure_ascii=False), status, actor, elapsed_ms, stamp, record_id),
        )
        db.execute(
            "INSERT INTO audit (record_id, document_id, at, actor, action, before, after, elapsed_ms, note, status_before, status_after) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                record_id,
                previous["document_id"],
                stamp,
                actor,
                action,
                json.dumps(before, ensure_ascii=False),
                json.dumps(after, ensure_ascii=False),
                elapsed_ms,
                note,
                previous["review_status"],
                status,
            ),
        )
        return _record(db.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone())


def _audit(r: sqlite3.Row) -> dict[str, Any]:
    keys = r.keys()
    return {
        "id": r["id"],
        "record_id": r["record_id"],
        "document_id": r["document_id"],
        "at": r["at"],
        "actor": r["actor"],
        "action": r["action"],
        "elapsed_ms": r["elapsed_ms"],
        "note": r["note"],
        "status_before": r["status_before"] if "status_before" in keys else None,
        "status_after": r["status_after"] if "status_after" in keys else None,
        "before": json.loads(r["before"]) if r["before"] else None,
        "after": json.loads(r["after"]) if r["after"] else None,
    }


def history(record_id: str) -> list[dict[str, Any]]:
    """Every review action on one record, newest first."""
    with connection() as db:
        rows = db.execute("SELECT * FROM audit WHERE record_id = ? ORDER BY id DESC", (record_id,)).fetchall()
    return [_audit(r) for r in rows]


def audit_log(document_id: Optional[str] = None) -> list[dict[str, Any]]:
    """The change log in order, for one document or all, including history of superseded AI records."""
    with connection() as db:
        if document_id is None:
            rows = db.execute("SELECT * FROM audit ORDER BY id").fetchall()
        else:
            rows = db.execute("SELECT * FROM audit WHERE document_id = ? ORDER BY id", (document_id,)).fetchall()
    return [_audit(r) for r in rows]


# --- AI runs ------------------------------------------------------------------------------------


def _run(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row else None


def create_run(
    document_id: str,
    model: str,
    prompt_version: str,
    page_from: Optional[int],
    page_to: Optional[int],
    candidates: int,
    batches: int,
    config: Optional[dict[str, Any]] = None,
) -> Optional[int]:
    """Start a run unless one is already active for this document. Returns the run id, or None when busy."""
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM llm_runs WHERE document_id = ? AND status = 'running'", (document_id,)).fetchone():
            return None
        cursor = db.execute(
            "INSERT INTO llm_runs (document_id, model, prompt_version, status, started_at, page_from, page_to, candidates, batches, config) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (document_id, model, prompt_version, "running", now(), page_from, page_to, candidates, batches, json.dumps(config or {}, sort_keys=True)),
        )
        return int(cursor.lastrowid)


def log_call(
    run_id: Optional[int],
    document_id: str,
    span_id: str,
    model: str,
    prompt_version: str,
    settings: dict[str, Any],
    status: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost: float,
    elapsed_ms: int,
    response: Optional[str],
    error: Optional[str],
) -> None:
    """One row per provider call: model, prompt version, decoding settings, tokens, time and the raw response."""
    with connection() as db:
        db.execute(
            "INSERT INTO llm_calls (run_id, document_id, span_id, at, model, prompt_version, settings, status, prompt_tokens, "
            "completion_tokens, cost, elapsed_ms, response, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                document_id,
                span_id,
                now(),
                model,
                prompt_version,
                json.dumps(settings, sort_keys=True),
                status,
                prompt_tokens,
                completion_tokens,
                cost,
                elapsed_ms,
                response,
                error,
            ),
        )


def run_calls(run_id: int) -> list[dict[str, Any]]:
    """Every logged provider call of one AI run."""
    with connection() as db:
        return [dict(r) for r in db.execute("SELECT * FROM llm_calls WHERE run_id = ? ORDER BY id", (run_id,))]


def fewshot_pool() -> dict[str, Any]:
    """Labeled passages and their reviewer-approved B0 records in real training documents that may be shared."""
    with connection() as db:
        passages = db.execute(
            f"{_PASSAGE_SELECT} JOIN documents d ON d.id = p.document_id "
            "WHERE d.partition = 'train' AND (d.synthetic = 0 OR ?) AND d.external_ok = 1 AND p.gold_label IN ('requirement', 'non_requirement')",
            (int(config.DEMO),),
        ).fetchall()
        records = db.execute(
            "SELECT r.* FROM records r JOIN documents d ON d.id = r.document_id "
            "WHERE r.method = 'b0' AND d.partition = 'train' AND (d.synthetic = 0 OR ?) AND d.external_ok = 1",
            (int(config.DEMO),),
        ).fetchall()
    return {"passages": [{**_passage(p), "document_id": p["document_id"]} for p in passages], "records": [_record(r) for r in records]}


def progress_run(run_id: int, failed: bool, prompt_tokens: int, completion_tokens: int, cost: float) -> None:
    """Count one finished call of an AI run."""
    with connection() as db:
        db.execute(
            "UPDATE llm_runs SET batches_done = batches_done + 1, batches_failed = batches_failed + ?, prompt_tokens = prompt_tokens + ?, "
            "completion_tokens = completion_tokens + ?, cost = cost + ? WHERE id = ?",
            (int(failed), prompt_tokens, completion_tokens, cost, run_id),
        )


def finish_run(run_id: int, status: str, elapsed_ms: int, records: int = 0, error: Optional[str] = None) -> None:
    """Mark an AI run as finished (done, failed or interrupted)."""
    with connection() as db:
        db.execute(
            "UPDATE llm_runs SET status = ?, finished_at = ?, elapsed_ms = ?, records = ?, error = ? WHERE id = ?",
            (status, now(), elapsed_ms, records, error, run_id),
        )


def latest_run(document_id: str) -> Optional[dict[str, Any]]:
    """The most recent AI run of a document, or None."""
    with connection() as db:
        return _run(db.execute("SELECT * FROM llm_runs WHERE document_id = ? ORDER BY id DESC LIMIT 1", (document_id,)).fetchone())


def latest_finished_runs() -> dict[str, dict[str, Any]]:
    """The latest finished AI run per document."""
    with connection() as db:
        rows = db.execute("SELECT * FROM llm_runs WHERE status = 'done' ORDER BY id").fetchall()
    return {r["document_id"]: dict(r) for r in rows}


def replace_ai_results(
    document_id: str, run_id: int, decisions: list[tuple[str, str, Optional[bool], Optional[str], str]], records: list[dict]
) -> None:
    """Swap in a finished run's results. Earlier AI records are replaced, but their review history is kept: those audit
    entries are re-keyed "superseded-run<N>:<record id>" so they stay exportable without attaching to the new records."""
    with connection() as db:
        previous = db.execute("SELECT MAX(run_id) FROM llm_passages WHERE document_id = ?", (document_id,)).fetchone()[0] or 0
        db.execute(
            "UPDATE audit SET record_id = 'superseded-run' || ? || ':' || record_id "
            "WHERE record_id IN (SELECT id FROM records WHERE document_id = ? AND method = 'ai')",
            (previous, document_id),
        )
        db.execute("DELETE FROM records WHERE document_id = ? AND method = 'ai'", (document_id,))
        db.execute("DELETE FROM llm_passages WHERE document_id = ?", (document_id,))
        db.executemany(
            "INSERT INTO llm_passages (span_id, document_id, run_id, status, is_requirement, modality, reason) VALUES (?,?,?,?,?,?,?)",
            [
                (span, document_id, run_id, status, None if is_req is None else int(is_req), modality, reason)
                for span, status, is_req, modality, reason in decisions
            ],
        )
        db.executemany(_INSERT_RECORD, _record_rows(document_id, "ai", records))


# --- gold requirement annotations ---------------------------------------------------------------
# One row per atomic requirement a labeler marked inside a passage: its exact source span and its numeric constraints.


def _gold(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": row["id"],
        "span_id": row["span_id"],
        "document_id": row["document_id"],
        "block_id": row["block_id"],
        "start_char": row["start_char"],
        "end_char": row["end_char"],
        "quoted_text": row["quoted_text"],
        "constraints": json.loads(row["constraints"]),
        "annotator": row["annotator"],
        "role": row["role"] if "role" in keys else "A",
        "component": row["component"] if "component" in keys else None,
        "action_or_state": row["action_or_state"] if "action_or_state" in keys else None,
        "modality": (row["modality"] if "modality" in keys else None) or "mandatory",
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_gold(document_id: str) -> list[dict[str, Any]]:
    """Every annotator's gold requirements in a document."""
    with connection() as db:
        rows = db.execute("SELECT * FROM gold_requirements WHERE document_id = ? ORDER BY span_id, start_char, id", (document_id,)).fetchall()
        return [_gold(r) for r in rows]


def get_gold(gold_id: int) -> Optional[dict[str, Any]]:
    """One gold requirement, or None."""
    with connection() as db:
        row = db.execute("SELECT * FROM gold_requirements WHERE id = ?", (gold_id,)).fetchone()
        return _gold(row) if row else None


def insert_gold(
    passage: dict[str, Any],
    start: int,
    end: int,
    quoted_text: str,
    constraints: list[dict],
    annotator: str,
    role: str = "A",
    fields: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """One annotator's (role A, B or adjudicated) atomic requirement in a passage, with its exact source span."""
    stamp = now()
    fields = fields or {}
    with connection() as db:
        cursor = db.execute(
            "INSERT INTO gold_requirements (span_id, document_id, block_id, start_char, end_char, quoted_text, constraints, annotator, "
            "created_at, updated_at, role, component, action_or_state, modality) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                passage["span_id"],
                passage["document_id"],
                passage["block_id"],
                start,
                end,
                quoted_text,
                json.dumps(constraints, ensure_ascii=False),
                annotator,
                stamp,
                stamp,
                role,
                fields.get("component"),
                fields.get("action_or_state"),
                fields.get("modality", "mandatory"),
            ),
        )
        return _gold(db.execute("SELECT * FROM gold_requirements WHERE id = ?", (cursor.lastrowid,)).fetchone())


def update_gold(
    gold_id: int, start: int, end: int, quoted_text: str, constraints: list[dict], annotator: str, fields: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Change a gold requirement's span, fields and constraints."""
    fields = fields or {}
    with connection() as db:
        db.execute(
            "UPDATE gold_requirements SET start_char = ?, end_char = ?, quoted_text = ?, constraints = ?, annotator = ?, updated_at = ?, "
            "component = ?, action_or_state = ?, modality = ? WHERE id = ?",
            (
                start,
                end,
                quoted_text,
                json.dumps(constraints, ensure_ascii=False),
                annotator,
                now(),
                fields.get("component"),
                fields.get("action_or_state"),
                fields.get("modality", "mandatory"),
                gold_id,
            ),
        )
        return _gold(db.execute("SELECT * FROM gold_requirements WHERE id = ?", (gold_id,)).fetchone())


def delete_gold(gold_id: int) -> None:
    """Delete one gold requirement."""
    with connection() as db:
        db.execute("DELETE FROM gold_requirements WHERE id = ?", (gold_id,))


def all_for_evaluation(partition: Optional[str], readonly: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Everything evaluation needs for one partition (or all), optionally read-only."""
    clause, args = ("", ())
    if partition and partition != "all":
        clause, args = (" WHERE d.partition = ?", (partition,))
    with connection(readonly) as db:
        documents = db.execute(f"SELECT d.id, d.filename, d.partition, d.synthetic, d.sha256 FROM documents d{clause}", args).fetchall()
        passages = db.execute(f"{_PASSAGE_SELECT} JOIN documents d ON d.id = p.document_id{clause}", args).fetchall()
        records = db.execute(f"SELECT r.* FROM records r JOIN documents d ON d.id = r.document_id{clause}", args).fetchall()
        originals = {
            r["id"]: json.loads(r["original"])
            for r in db.execute(f"SELECT r.id, r.original FROM records r JOIN documents d ON d.id = r.document_id{clause}", args)
        }
        audit = db.execute(
            f"SELECT a.*, r.method FROM audit a JOIN records r ON r.id = a.record_id JOIN documents d ON d.id = a.document_id{clause}", args
        ).fetchall()
        blocks = {
            (r["document_id"], r["block_id"]): r["text"]
            for r in db.execute(f"SELECT b.document_id, b.block_id, b.text FROM blocks b JOIN documents d ON d.id = b.document_id{clause}", args)
        }
        # A database the app has not opened since the gold table was added has no such table yet: no gold.
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        has_gold = "gold_requirements" in tables
        gold = (
            db.execute(f"SELECT g.* FROM gold_requirements g JOIN documents d ON d.id = g.document_id{clause}", args).fetchall() if has_gold else []
        )
        annotations = _annotations(db, f"JOIN documents d ON d.id = a.document_id{clause}", args)
        runs = db.execute(
            f"SELECT r.* FROM llm_runs r JOIN documents d ON d.id = r.document_id{clause}"
            + (" AND" if clause else " WHERE")
            + " r.status = 'done' ORDER BY r.id",
            args,
        ).fetchall()
        calls = (
            db.execute(
                f"SELECT c.* FROM llm_calls c JOIN llm_runs r ON r.id = c.run_id JOIN documents d ON d.id = r.document_id{clause}"
                + (" AND" if clause else " WHERE")
                + " r.status = 'done' ORDER BY c.id",
                args,
            ).fetchall()
            if "llm_calls" in tables
            else []
        )
    from .annotation import final_gold

    gold_all = [_gold(g) for g in gold]
    final_labels = {p["span_id"]: p["gold_label"] for p in passages}
    by_span: dict[str, list[dict]] = {}
    for g in gold_all:
        by_span.setdefault(g["span_id"], []).append(g)
    gold_final = []
    for span, rows in by_span.items():
        chosen, _ = final_gold(rows)
        if chosen and final_labels.get(span) == "requirement":
            gold_final += chosen
    return {
        "llm_runs": [{**dict(r), "config": json.loads(r["config"]) if "config" in r.keys() else {}} for r in runs],
        "llm_calls": [dict(c) for c in calls],
        "gold": gold_final,  # the final gold requirements (adjudicated, agreed or single-annotated)
        "gold_all": gold_all,  # every annotator's rows, for agreement
        "annotations": annotations,
        "documents": [dict(d) for d in documents],
        "passages": [{**_with_annotations(_passage(p), annotations), "document_id": p["document_id"]} for p in passages],
        "records": [{**_record(r), "original": originals[r["id"]]} for r in records],
        "audit": [dict(a) for a in audit],
        "blocks": blocks,
    }
