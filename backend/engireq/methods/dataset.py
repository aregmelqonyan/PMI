"""Read-only access to gold labels for training and tuning learned methods.

The database is opened in SQLite read-only mode, so nothing in this module can write to it. Models are fitted on
``training_set`` (train split) and their settings chosen on ``validation_set`` (validation split). No function here
returns test passages, and ``check_training_data`` refuses any that reach it: the test split is never used to fit,
tune or choose anything.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Optional
from collections.abc import Iterable

from .. import config, store

TRAINING_PARTITION = "train"
VALIDATION_PARTITION = "validation"
BINARY_LABELS = {"requirement": True, "non_requirement": False}  # "uncertain" is left out, as in evaluation


@dataclass(frozen=True)
class LabeledPassage:
    span_id: str
    document_id: str
    partition: str
    synthetic: bool
    text: str
    label: bool


def _connect() -> sqlite3.Connection:
    if not store.DB_PATH.is_file():
        raise FileNotFoundError(f"No database at {store.DB_PATH}.")
    db = sqlite3.connect(f"{store.DB_PATH.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def labeled_passages(partitions: Iterable[str]) -> list[LabeledPassage]:
    """Passages with a binary gold label in the given partitions, ordered by document and position."""
    wanted = sorted(set(partitions))
    if not wanted:
        return []
    marks = ",".join("?" * len(wanted))
    db = _connect()
    try:
        rows = db.execute(
            f"""SELECT p.span_id, p.document_id, p.data, p.gold_label, d.partition, d.synthetic
                FROM passages p JOIN documents d ON d.id = p.document_id
                WHERE p.gold_label IN ('requirement', 'non_requirement') AND d.partition IN ({marks})
                ORDER BY d.id, p.ordinal""",
            wanted,
        ).fetchall()
    finally:
        db.close()
    return [
        LabeledPassage(
            r["span_id"], r["document_id"], r["partition"], bool(r["synthetic"]), json.loads(r["data"])["text"], BINARY_LABELS[r["gold_label"]]
        )
        for r in rows
    ]


def _split_set(partition: str, include_synthetic: bool) -> list[LabeledPassage]:
    passages = labeled_passages([partition])
    leaked = {p.document_id for p in passages if p.partition != partition}
    if leaked:  # defensive: the query above already restricts the partition
        raise RuntimeError(f"Documents outside the {partition} split were returned: {sorted(leaked)}")
    return [p for p in passages if include_synthetic or not p.synthetic]


def training_set(include_synthetic: Optional[bool] = None) -> list[LabeledPassage]:
    """Labeled passages from train documents only. Synthetic documents are left out, except in demo mode."""
    return _split_set(TRAINING_PARTITION, config.DEMO if include_synthetic is None else include_synthetic)


def validation_set(include_synthetic: Optional[bool] = None) -> list[LabeledPassage]:
    """Labeled passages from validation documents only, for choosing settings. Never the test split."""
    return _split_set(VALIDATION_PARTITION, config.DEMO if include_synthetic is None else include_synthetic)


def check_training_data(train: list[LabeledPassage], validation: list[LabeledPassage]) -> None:
    """Raise ValueError when these passages may not, or cannot, be used to fit (train) and tune (validation) a detector."""
    for passages, partition in ((train, TRAINING_PARTITION), (validation, VALIDATION_PARTITION)):
        outside = sorted({p.document_id for p in passages if p.partition != partition})
        if outside:
            raise ValueError(f"Learned detectors use only {partition} documents here. Not {partition}: {outside}")
        synthetic = sorted({p.document_id for p in passages if p.synthetic})
        if synthetic and not config.DEMO:
            raise ValueError(f"Learned detectors use real gold labels only. Synthetic documents: {synthetic}")
    if {p.document_id for p in train} & {p.document_id for p in validation}:
        raise ValueError("A document appears in both train and validation.")
    positives = sum(p.label for p in train)
    problem = too_few_labels(positives, len(train) - positives, len({p.document_id for p in train}))
    if problem:
        raise ValueError(f"Train split: {problem}")
    positives = sum(p.label for p in validation)
    problem = too_few_labels(positives, len(validation) - positives, minimum=config.B1_MIN_VALIDATION_LABELS_PER_CLASS)
    if problem:
        raise ValueError(f"Validation split: {problem}")


def passages_for_documents(document_ids: Iterable[str]) -> list[dict]:
    """Every passage (labeled or not) of the given documents, as stored, for building context windows."""
    wanted = sorted(set(document_ids))
    if not wanted:
        return []
    db = _connect()
    try:
        rows = db.execute(
            f"SELECT document_id, data FROM passages WHERE document_id IN ({','.join('?' * len(wanted))}) ORDER BY document_id, ordinal", wanted
        ).fetchall()
    finally:
        db.close()
    return [{**json.loads(r["data"]), "document_id": r["document_id"]} for r in rows]


def _position(span_id: str) -> int:
    """Span ids end with the passage's running number in its document (see ``baseline.Extractor.next_span``)."""
    return int(span_id.rsplit(":", 1)[1])


def context_windows(passages: list[dict], max_chars: int = 400) -> dict[str, str]:
    """Context for each passage: its section header and the previous and next passages of the same document.

    Each neighbour is cut to ``max_chars`` characters. The passage text itself is not part of the context.
    """
    by_document: dict[str, list[dict]] = {}
    for p in passages:
        by_document.setdefault(p["document_id"], []).append(p)
    contexts: dict[str, str] = {}
    for rows in by_document.values():
        rows.sort(key=lambda p: _position(p["span_id"]))
        for i, p in enumerate(rows):
            parts = []
            if p.get("section"):
                parts.append(f"Section: {p['section'][:max_chars]}")
            if i > 0:
                parts.append(f"Before: {rows[i - 1]['text'][-max_chars:]}")
            if i + 1 < len(rows):
                parts.append(f"After: {rows[i + 1]['text'][:max_chars]}")
            contexts[p["span_id"]] = " | ".join(parts)
    return contexts


def too_few_labels(requirement: int, non_requirement: int, documents: Optional[int] = None, minimum: Optional[int] = None) -> Optional[str]:
    """Why there are too few real gold labels to train or report a learned method, or None when there are enough."""
    problems = []
    minimum = config.B1_MIN_LABELS_PER_CLASS if minimum is None else minimum
    if documents is not None and documents < config.B1_MIN_TRAIN_DOCUMENTS:
        problems.append(f"{documents} document(s) with labels, need at least {config.B1_MIN_TRAIN_DOCUMENTS}")
    for name, count in (("requirement", requirement), ("not-a-requirement", non_requirement)):
        if count < minimum:
            problems.append(f"{count} '{name}' labels, need at least {minimum}")
    return ("Too few real gold labels: " + "; ".join(problems) + ".") if problems else None
