"""Pure metric functions (proposal section 4.8). No storage access, so each can be checked against hand-computed values.

Every function returns None where a value is undefined (for example no labels or a zero denominator); callers
show "no labels yet" or "—" for None and never substitute a number.
"""

from __future__ import annotations

import random
from typing import Any, Optional
from collections.abc import Callable, Iterable

from . import config
from .validate import normalize_words

_UPPER = {"<", "<="}
_LOWER = {">", ">="}


def safe(numerator: float, denominator: float) -> Optional[float]:
    """numerator / denominator, or None when the denominator is zero."""
    return numerator / denominator if denominator else None


def prf(tp: int, fp: int, fn: int) -> dict[str, Optional[float]]:
    """Precision, recall and F1 from counts; None where a value is undefined."""
    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if (tp + fp + fn) and tp == 0 else None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def macro_f1(counts: dict[str, int]) -> Optional[float]:
    """Mean of the requirement-class F1 and the non-requirement-class F1 (whose positives are true negatives)."""
    positive = prf(counts["tp"], counts["fp"], counts["fn"])["f1"]
    negative = prf(counts["tn"], counts["fn"], counts["fp"])["f1"]
    return None if positive is None or negative is None else (positive + negative) / 2


def add_counts(rows: Iterable[dict[str, int]], keys: Iterable[str]) -> dict[str, int]:
    """Sum the given count keys over rows (for example over documents)."""
    rows = list(rows)
    return {k: sum(row.get(k, 0) for row in rows) for k in keys}


def bootstrap_ci(
    per_document: list[dict[str, int]],
    statistic: Callable[[dict[str, int]], Optional[float]],
    resamples: Optional[int] = None,
    seed: Optional[int] = None,
) -> Optional[list[float]]:
    """95% percentile interval from resampling whole documents with replacement.

    Counts of the resampled documents are summed and the statistic is computed on the sum, so passages from one
    document always stay together. Needs at least two documents. Resamples where the statistic is undefined are
    skipped. The fixed seed makes every interval reproducible, and each statistic sees the same resamples.
    """
    if len(per_document) < 2:
        return None
    resamples = config.BOOTSTRAP_RESAMPLES if resamples is None else resamples
    generator = random.Random(config.BOOTSTRAP_SEED if seed is None else seed)
    keys = sorted({k for row in per_document for k in row})
    samples = []
    for _ in range(resamples):
        picks = [generator.choice(per_document) for _ in per_document]
        value = statistic(add_counts(picks, keys))
        if value is not None:
            samples.append(value)
    if not samples:
        return None
    samples.sort()
    return [samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]]


# --- calibration --------------------------------------------------------------------------------
# Built from additive counts, so documents can be summed and resampled like every other metric.

CALIBRATION_BINS = 10


def _bin(score: float, bins: int) -> int:
    return min(int(score * bins), bins - 1)  # equal-width bins; a score of exactly 1.0 falls in the last bin


def calibration_counts(scores: list[float], labels: list[bool], bins: int = CALIBRATION_BINS) -> dict[str, float]:
    """Sufficient statistics: per bin the count, the sum of scores and the number of true requirements."""
    counts: dict[str, float] = {"n": len(scores), "sq_error": sum((s - float(y)) ** 2 for s, y in zip(scores, labels, strict=False))}
    for b in range(bins):
        counts[f"n{b}"] = counts[f"s{b}"] = counts[f"y{b}"] = 0
    for s, y in zip(scores, labels, strict=False):
        b = _bin(s, bins)
        counts[f"n{b}"] += 1
        counts[f"s{b}"] += s
        counts[f"y{b}"] += float(y)
    return counts


def ece(counts: dict[str, float], bins: int = CALIBRATION_BINS) -> Optional[float]:
    """Expected calibration error: sum over bins of (bin share) x |observed requirement rate - mean score|."""
    n = counts.get("n", 0)
    if not n:
        return None
    total = 0.0
    for b in range(bins):
        nb = counts.get(f"n{b}", 0)
        if nb:
            total += nb / n * abs(counts[f"y{b}"] / nb - counts[f"s{b}"] / nb)
    return total


def brier(counts: dict[str, float]) -> Optional[float]:
    """Mean squared difference between the score and the 0/1 gold label."""
    return safe(counts.get("sq_error", 0.0), counts.get("n", 0))


def reliability(counts: dict[str, float], bins: int = CALIBRATION_BINS) -> list[dict[str, Any]]:
    """The reliability curve as a table: per bin, mean score against observed requirement rate."""
    rows = []
    for b in range(bins):
        nb = counts.get(f"n{b}", 0)
        rows.append(
            {
                "low": b / bins,
                "high": (b + 1) / bins,
                "count": int(nb),
                "mean_score": counts[f"s{b}"] / nb if nb else None,
                "requirement_rate": counts[f"y{b}"] / nb if nb else None,
            }
        )
    return rows


# --- source links -------------------------------------------------------------------------------


def span_iou(a: tuple[str, int, int], b: tuple[str, int, int]) -> float:
    """Intersection over union of two character spans (block_id, start, end). Spans in different blocks score 0."""
    if a[0] != b[0]:
        return 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[1], b[1]))
    union = (a[2] - a[1]) + (b[2] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_pairs(gold: list[tuple[str, int, int]], predicted: list[tuple[str, int, int]], threshold: float) -> list[tuple[int, int, float]]:
    """One-to-one (gold index, predicted index, IoU) pairs with IoU >= threshold, pairing the highest IoU first."""
    pairs = sorted(((span_iou(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(predicted)), reverse=True)
    used_gold: set[int] = set()
    used_predicted: set[int] = set()
    matched = []
    for iou, gi, pi in pairs:
        if iou < threshold:
            break
        if gi not in used_gold and pi not in used_predicted:
            used_gold.add(gi)
            used_predicted.add(pi)
            matched.append((gi, pi, iou))
    return matched


def match_spans(gold: list[tuple[str, int, int]], predicted: list[tuple[str, int, int]], threshold: float) -> int:
    """Number of one-to-one gold/predicted pairs with IoU >= threshold, pairing the highest IoU first."""
    return len(match_pairs(gold, predicted, threshold))


def link_counts(gold: list[tuple[str, int, int]], predicted: list[tuple[str, int, int]], threshold: float) -> dict[str, int]:
    """Linked spans, gold spans and predicted spans, for source-link accuracy."""
    return {"linked": match_spans(gold, predicted, threshold), "gold": len(gold), "predicted": len(predicted)}


# --- numeric constraints ------------------------------------------------------------------------


def _condition(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = normalize_words(value)
    return normalized or None


def constraint_key(constraint: dict) -> tuple:
    """What must agree for an exact match: operator, value, unit and condition (wording normalized)."""
    value = constraint.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = round(float(value), 6)
    elif value is not None:
        value = ("not a number", repr(value))  # model output is compared as given; it can never equal a gold number
    return (constraint.get("operator"), value, constraint.get("unit") or None, _condition(constraint.get("condition")))


def _direction(operator: Optional[str]) -> Optional[str]:
    return "upper" if operator in _UPPER else "lower" if operator in _LOWER else None


def match_constraints(gold: list[dict], predicted: list[dict]) -> dict[str, int]:
    """One-to-one exact matching of constraint keys.

    Returns tp (exact matches), fp (predicted without an exact gold match), fn (gold without an exact predicted match)
    and reversed_operator: among the unmatched, pairs whose value, unit and condition agree but whose operator points
    the other way (for example >= where the source means <=). Those are already counted as one fp and one fn.
    """
    remaining = [constraint_key(c) for c in predicted]
    unmatched_gold = []
    tp = 0
    for key in (constraint_key(c) for c in gold):
        if key in remaining:
            remaining.remove(key)
            tp += 1
        else:
            unmatched_gold.append(key)
    reversed_count = 0
    for key in unmatched_gold:
        for candidate in remaining:
            gold_dir, predicted_dir = _direction(key[0]), _direction(candidate[0])
            if gold_dir and predicted_dir and gold_dir != predicted_dir and key[1:] == candidate[1:]:
                remaining.remove(candidate)
                reversed_count += 1
                break
    fp = len(predicted) - tp
    fn = len(gold) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "reversed_operator": reversed_count}


# --- inter-annotator agreement ------------------------------------------------------------------

ANNOTATION_LABELS = ("requirement", "non_requirement", "uncertain")


def kappa_counts(pairs: list[tuple[str, str]]) -> dict[str, int]:
    """Agreement table of (annotator A label, annotator B label) pairs, as additive counts."""
    counts = {f"{a}|{b}": 0 for a in ANNOTATION_LABELS for b in ANNOTATION_LABELS}
    for a, b in pairs:
        counts[f"{a}|{b}"] += 1
    counts["n"] = len(pairs)
    return counts


def cohen_kappa(counts: dict[str, int]) -> Optional[float]:
    """Cohen's kappa = (observed agreement - chance agreement) / (1 - chance agreement).

    None when there are no pairs, or when chance agreement is 1 (both annotators used one and the same label only).
    """
    n = counts.get("n", 0)
    if not n:
        return None
    observed = sum(counts.get(f"{l}|{l}", 0) for l in ANNOTATION_LABELS) / n
    share_a = {l: sum(counts.get(f"{l}|{m}", 0) for m in ANNOTATION_LABELS) / n for l in ANNOTATION_LABELS}
    share_b = {l: sum(counts.get(f"{m}|{l}", 0) for m in ANNOTATION_LABELS) / n for l in ANNOTATION_LABELS}
    chance = sum(share_a[l] * share_b[l] for l in ANNOTATION_LABELS)
    return None if chance >= 1 else (observed - chance) / (1 - chance)


def observed_agreement(counts: dict[str, int]) -> Optional[float]:
    """Share of passages both annotators labeled the same."""
    return safe(sum(counts.get(f"{l}|{l}", 0) for l in ANNOTATION_LABELS), counts.get("n", 0))


def _same_text(a: Any, b: Any) -> bool:
    norm = lambda v: normalize_words(v) if isinstance(v, str) and v.strip() else None  # noqa: E731
    return norm(a) == norm(b)


def span_agreement_counts(a_rows: list[dict], b_rows: list[dict], threshold: float) -> dict[str, float]:
    """Span and field agreement between two annotators' requirements in one passage (additive counts).

    Spans are matched one to one at IoU >= threshold. For each matched pair, constraints are compared by exact match
    (operator, value, unit, condition) and component, action/state and modality by normalized equality.
    """
    span = lambda r: (r["block_id"], r["start_char"], r["end_char"])  # noqa: E731
    pairs = match_pairs([span(r) for r in a_rows], [span(r) for r in b_rows], threshold)
    counts: dict[str, float] = {
        "a": len(a_rows),
        "b": len(b_rows),
        "matched": len(pairs),
        "iou_sum": sum(iou for _, _, iou in pairs),
        "c_tp": 0,
        "c_fp": 0,
        "c_fn": 0,
        "component_same": 0,
        "action_same": 0,
        "modality_same": 0,
    }
    for ai, bi, _ in pairs:
        a, b = a_rows[ai], b_rows[bi]
        c = match_constraints(a["constraints"], b["constraints"])
        counts["c_tp"] += c["tp"]
        counts["c_fp"] += c["fp"]
        counts["c_fn"] += c["fn"]
        counts["component_same"] += _same_text(a.get("component"), b.get("component"))
        counts["action_same"] += _same_text(a.get("action_or_state"), b.get("action_or_state"))
        counts["modality_same"] += (a.get("modality") or "mandatory") == (b.get("modality") or "mandatory")
    return counts


def span_agreement(counts: dict[str, float]) -> Optional[float]:
    """F1-style span agreement: 2 x matched / (spans of A + spans of B)."""
    return safe(2 * counts.get("matched", 0), counts.get("a", 0) + counts.get("b", 0))
