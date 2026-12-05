"""Shared output types, the B0 wrapper over stored results, and record filling for detector-only methods."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional
from collections.abc import Callable

from .. import BASELINE_VERSION
from ..baseline import extract_passage_fields
from ..parse import Block
from ..validate import validate_record


class ModelIntegrityError(RuntimeError):
    """A learned method's saved files do not match their manifest."""


@dataclass(frozen=True)
class PassageDecision:
    span_id: str
    is_requirement: bool
    modality: str
    reason: str
    score: Optional[float] = None  # model probability for learned methods, None for rules
    source: str = ""  # how the decision was obtained, e.g. "rules", "out_of_fold", "model"


@dataclass
class MethodResult:
    """One method's output on a set of passages. Records are {"record", "validation", "document_id", "original"}."""

    method: str
    decisions: dict[str, PassageDecision] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)


def decide_without_leakage(
    passages: list[dict],
    partition_of: dict[str, str],
    training_documents: set[str],
    selection_documents: set[str],
    threshold: float,
    name: str,
    score_unseen: Callable[[list[dict]], list[Optional[float]]],
) -> tuple[dict[str, PassageDecision], dict[str, int]]:
    """Decisions of a learned detector, leaving out every passage its model could have learned from.

    Training documents are never scored: the model has seen them. A document that was used for fitting or for
    choosing settings and now sits in the test partition is skipped too, so it can never count as held-out evidence.
    Every other passage is scored by ``score_unseen``, which may return None for a passage it has no score for.
    """
    decisions: dict[str, PassageDecision] = {}
    skipped = {"training_document": 0, "test_document_in_training": 0, "not_scored": 0}
    unseen: list[dict] = []
    for p in passages:
        doc = p["document_id"]
        if doc in (training_documents | selection_documents) and partition_of.get(doc) == "test":
            skipped["test_document_in_training"] += 1
        elif doc in training_documents:
            skipped["training_document"] += 1
        else:
            unseen.append(p)
    for p, score in zip(unseen, score_unseen(unseen), strict=False):
        if score is None:
            skipped["not_scored"] += 1
        else:
            decisions[p["span_id"]] = _decision(p["span_id"], score, threshold, name, "model")
    return decisions, skipped


def _decision(span_id: str, score: float, threshold: float, name: str, source: str) -> PassageDecision:
    positive = score >= threshold
    reason = f"{name} score {score:.3f} {'≥' if positive else '<'} {threshold}"
    # A binary detector does not distinguish recommendations from other non-requirements.
    return PassageDecision(span_id, positive, "mandatory" if positive else "informational", reason, score, source)


def detector_records(
    method: str, id_prefix: str, passage: dict, decision: PassageDecision, block_text: str, sha256: str, b0_originals: list[dict]
) -> list[dict[str, Any]]:
    """Records for one passage a detector marked as a requirement, with fields filled by B0's rules.

    When B0 already extracted this passage at ingestion, those original records are reused, because they include
    list-stem context that a single passage does not carry. Otherwise B0's field rules run on the passage alone.
    Every record is then checked by the same validator as all other methods.
    """
    detector_note = f"detector:{method}" + (f" score={decision.score:.3f}" if decision.score is not None else "")
    fields_note = f"fields:{BASELINE_VERSION}"
    if b0_originals:
        built = []
        for original in b0_originals:
            record = copy.deepcopy(original)
            record["requirement_id"] = f"{id_prefix}_{original['requirement_id']}"
            record["trace"] = [detector_note, fields_note + " (stored extraction)"] + record["trace"]
            record["method"] = f"{method}+{fields_note}"
            built.append(record)
    else:
        block = Block(passage["block_id"], passage.get("page"), block_text, line_starts=[0])
        built = []
        for index, requirement in enumerate(
            extract_passage_fields(
                block, passage["start_char"], passage["end_char"], passage["span_id"], passage["document_id"], sha256, passage.get("section")
            ),
            start=1,
        ):
            record = requirement.model_dump()
            record["requirement_id"] = f"{id_prefix}_{passage['span_id'].replace(':', '_')}_{index:02d}"
            record["evidence"]["rects"] = passage.get("rects") or []  # line boxes of the whole passage
            record["trace"] = [detector_note, fields_note + " (passage on its own)"] + record["trace"]
            record["method"] = f"{method}+{fields_note}"
            built.append(record)
    return [{"record": r, "original": r, "document_id": passage["document_id"], "validation": validate_record(r, block_text)} for r in built]
