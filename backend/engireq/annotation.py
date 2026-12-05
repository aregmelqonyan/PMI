"""How two independent annotations and an optional adjudication combine into the gold standard.

Annotators A and B label each passage (requirement / non_requirement / uncertain) and, for requirements, mark each
atomic requirement with its source span and fields. Each annotation is stored separately. The final gold is:

1. the adjudicated annotation, when there is one;
2. otherwise the shared answer, when A and B both annotated and agree exactly;
3. otherwise the single annotation, when only one annotator has annotated (reported as single-annotated);
4. otherwise none: A and B disagree and nobody has adjudicated. The passage is left out of scoring and counted.

Nothing here guesses: a disagreement is never resolved automatically.
"""

from __future__ import annotations

from typing import Any, Optional

from .metrics import constraint_key
from .validate import normalize_words

ROLES = ("A", "B", "adjudicated")


def final_label(labels: dict[str, Optional[str]]) -> tuple[Optional[str], str]:
    """(final label or None, how it was decided): adjudicated, agreed, single:A, single:B, disputed or none."""
    if labels.get("adjudicated"):
        return labels["adjudicated"], "adjudicated"
    a, b = labels.get("A"), labels.get("B")
    if a and b:
        return (a, "agreed") if a == b else (None, "disputed")
    if a or b:
        return (a or b), ("single:A" if a else "single:B")
    return None, "none"


def _text(value: Any) -> Optional[str]:
    return normalize_words(value) or None if isinstance(value, str) else None


def gold_key(row: dict[str, Any]) -> tuple:
    """What must be identical for two annotators' requirement to count as the same answer."""
    return (
        row["block_id"],
        row["start_char"],
        row["end_char"],
        _text(row.get("component")),
        _text(row.get("action_or_state")),
        row.get("modality") or "mandatory",
        tuple(sorted((str(c.get("parameter") or "").lower(),) + tuple(map(str, constraint_key(c))) for c in row["constraints"])),
    )


def final_gold(rows: list[dict[str, Any]]) -> tuple[Optional[list[dict[str, Any]]], str]:
    """The final gold requirements of one passage, from every role's rows, and how they were decided."""
    by_role = {role: [r for r in rows if r.get("role", "A") == role] for role in ROLES}
    if by_role["adjudicated"]:
        return by_role["adjudicated"], "adjudicated"
    a, b = by_role["A"], by_role["B"]
    if a and b:
        same = sorted(map(gold_key, a)) == sorted(map(gold_key, b))
        return (a, "agreed") if same else (None, "disputed")
    if a or b:
        return (a or b), ("single:A" if a else "single:B")
    return None, "none"
