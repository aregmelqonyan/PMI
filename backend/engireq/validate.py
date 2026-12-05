"""Deterministic checks (proposal sections 3.4 and 4.3).

The validator shares only number and unit parsing with the extractors. Its polarity table is separate, so a wrong
operator from any source (rules, a language model or a reviewer edit) is caught against the quoted words.
Passing means the record is consistent with its source text. It does not mean the record is correct engineering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import ValidationError

from .schema import Requirement
from .units import NUMBER, NUMBER_RE, UNIT, UNIT_RE, UNRESOLVED_RE, canonical_unit, is_canonical_unit, parse_number, to_absolute_c

_NEG = r"(?:not|never|no)\b(?:\s+[\w-]+){0,3}\s+"
_UPPER_EVIDENCE = re.compile(
    rf"{_NEG}(?:exceed\w*|more|greater|higher|larger|longer|above|over)\b|at\s+most|up\s+to|maximum|\bmax\b|within"
    r"|(?:less|lower|smaller)\s+than\s+or\s+equal|\bor\s+(?:less|lower|below|fewer|smaller)\b|≤|<=",
    re.I,
)
_LOWER_EVIDENCE = re.compile(
    rf"{_NEG}(?:less|fewer|lower|smaller|shorter|below|under|beneath)\b|at\s+least|minimum|\bmin\b"
    r"|(?:greater|more|higher)\s+than\s+or\s+equal|\bor\s+(?:more|greater|higher|above|larger)\b|≥|>=",
    re.I,
)
_PLAIN_UPPER = re.compile(r"\b(?:less|fewer|lower|smaller|shorter)\s+than\b|\bbelow\b|\bunder\b|\bbeneath\b|<", re.I)
_PLAIN_LOWER = re.compile(r"\bexceed\w*|\b(?:greater|more|higher|larger|longer)\s+than\b|\babove\b|\bover\b|>", re.I)
_RANGE = re.compile(r"\bbetween\b|\bfrom\b|\bto\b|–|—", re.I)
# Inclusive (<=, >=) versus strict (<, >) wording. "not more than" is inclusive; "more than" is strict.
_INCLUSIVE = re.compile(
    rf"{_NEG}(?:exceed\w*|more|greater|higher|larger|longer|above|over|less|fewer|lower|smaller|shorter|below|under|beneath)\b"
    r"|at\s+(?:most|least)|up\s+to|maximum|minimum|\bmax\b|\bmin\b|within|or\s+equal"
    r"|\bor\s+(?:less|lower|below|fewer|smaller|more|greater|higher|above|larger)\b|≤|≥|<=|>=|=<|=>",
    re.I,
)
_STRICT = re.compile(
    r"\bexceed\w*|\b(?:less|fewer|lower|smaller|shorter|greater|more|higher|larger|longer)\s+than\b"
    r"|\b(?:below|under|beneath|above|over)\b|(?<![<>=])[<>](?!=)",
    re.I,
)

BLOCKING_FLAGS = {"tbd_value", "conflicting_threshold"}
INHERITED_FLAGS = {"inherited_subject", "inherited_list_stem"}
TEXT_FIELDS = ["component", "action_or_state", "condition", "exception"]

FLAG_TEXT = {
    "vague_term": "Wording is vague",
    "undefined_unit": "Number has no recognized unit",
    "ambiguous_unit": "Unit is ambiguous (g can be grams or acceleration)",
    "unclear_reference": "Unclear reference",
    "mixed_obligation": "Several kinds of limit in one statement",
    "conflicting_threshold": "Lower bound is above upper bound",
    "operator_not_stated": "Quantity has no stated comparator",
    "implicit_requirement": "No modal verb, inferred from a limit pattern",
    "inherited_subject": "Subject inherited from an earlier clause",
    "inherited_list_stem": "Subject inherited from a list stem",
    "decimal_comma": "Decimal comma was interpreted as a decimal point",
    "ambiguous_number": "A number such as 1.000 was read with a decimal point; it may mean one thousand",
    "missing_component": "No subject found",
    "tbd_value": "Source leaves a value open (TBD, TBR, TBC, to be determined, or a placeholder)",
    "span_not_stated": "The model gave no character offsets for its quote",
}


@dataclass(frozen=True)
class ValidatorConfig:
    """Which deterministic checks run. The default runs all of them; the others exist only for ablation studies.

    span: the evidence quote must be the source text at its stated offsets, and each constraint's words must lie there.
    grounding: text fields and constraint conditions must be worded as in the source.
    values / units / polarity: each constraint's number, unit and operator direction must agree with its words.
    """

    enabled: bool = True
    schema: bool = True
    span: bool = True
    grounding: bool = True
    values: bool = True
    units: bool = True
    polarity: bool = True
    blocking_flags: bool = True

    def name(self) -> str:
        """A short description of which checks are on, for reports."""
        if not self.enabled:
            return "off"
        off = [f for f in ("schema", "span", "grounding", "values", "units", "polarity", "blocking_flags") if not getattr(self, f)]
        return "full" if not off else "without " + ", ".join(off)


FULL = ValidatorConfig()
OFF = ValidatorConfig(enabled=False)


def normalize_words(text: str) -> str:
    """Compare wording while ignoring case, hyphenation and spacing."""
    text = re.sub(r"[-‐‑–—_/]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip(" .,;:\"'“”‘’()")


def _check(checks: list[dict], check_id: str, label: str, status: str, detail: str) -> None:
    checks.append({"id": check_id, "label": label, "status": status, "detail": detail})


_QUANTITY = re.compile(rf"{NUMBER}\s*(?:{UNIT})?")


def _comparator_words(surface: str) -> str:
    """The surface without its quantities: the comparison words before or after a number remain, while the unit
    right after a number is removed, so "less than 5 min" is not read as "minimum"."""
    return _QUANTITY.sub(" | ", surface)


def _polarity_problem(surface: str, operator: Optional[str], range_bound: bool) -> Optional[str]:
    if operator is None or range_bound:
        return None
    words = _comparator_words(surface)
    if _UPPER_EVIDENCE.search(words):
        return None if operator in ("<=", "<") else f"Source wording sets an upper limit, but the operator is {operator}."
    if _LOWER_EVIDENCE.search(words):
        return None if operator in (">=", ">") else f"Source wording sets a lower limit, but the operator is {operator}."
    if _PLAIN_UPPER.search(words) and operator not in ("<", "<="):
        return f"Source wording says below, but the operator is {operator}."
    if _PLAIN_LOWER.search(words) and operator not in (">", ">="):
        return f"Source wording says above, but the operator is {operator}."
    return None


def _strictness_problem(surface: str, operator: Optional[str], range_bound: bool) -> Optional[str]:
    """Inclusive wording ("not exceed", "at least", "≤") needs <= or >=; strict wording ("less than", "<") needs < or >."""
    if operator not in ("<", "<=", ">", ">=") or range_bound:
        return None
    words = _comparator_words(surface)
    if _INCLUSIVE.search(words):
        return None if operator in ("<=", ">=") else f"Source wording includes the limit itself, but the operator {operator} excludes it."
    if _STRICT.search(words):
        return None if operator in ("<", ">") else f"Source wording excludes the limit itself, but the operator {operator} includes it."
    return None


def _is_range(surface: str, numbers: list[float]) -> bool:
    """Two numbers with range wording, or with both an upper and a lower comparator ("at least 10 and at most 20 mm")."""
    if len(numbers) < 2:
        return False
    return bool(_RANGE.search(surface)) or bool(_UPPER_EVIDENCE.search(surface) and _LOWER_EVIDENCE.search(surface))


def threshold_conflicts(constraints: list[dict]) -> list[str]:
    """Lower bounds above upper bounds in the same unit, recomputed here instead of trusting the extractor's flags."""
    problems = []
    by_unit: dict[Any, dict[str, list[float]]] = {}
    for c in constraints:
        value = c.get("value") if isinstance(c, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        side = "lower" if c.get("operator") in (">=", ">") else "upper" if c.get("operator") in ("<=", "<") else None
        if side:
            by_unit.setdefault(c.get("unit"), {"lower": [], "upper": []})[side].append(value)
    for unit, sides in by_unit.items():
        if sides["lower"] and sides["upper"] and max(sides["lower"]) > min(sides["upper"]):
            problems.append(f"Lower bound {max(sides['lower']):g} is above upper bound {min(sides['upper']):g}{f' {unit}' if unit else ''}.")
    return problems


def constraint_problems(constraint: dict, index: int, block_text: Optional[str], start: int, end: int, checks: ValidatorConfig = FULL) -> list[str]:
    """Why one constraint disagrees with its quoted words (empty when it agrees)."""
    surface = constraint.get("surface_text") or ""
    c_start, c_end = constraint.get("start_char"), constraint.get("end_char")
    located = (
        block_text is not None
        and isinstance(c_start, int)
        and isinstance(c_end, int)
        and block_text[c_start:c_end] == surface
        and start <= c_start
        and c_end <= end
    )
    if checks.span and not located:
        return [f"Constraint {index}: “{surface}” is not inside the evidence span."]
    problems = []
    numbers = [parse_number(m.group(0))[0] for m in NUMBER_RE.finditer(surface)]
    value = constraint.get("value")
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if checks.values:
        if value is not None and not (numeric and any(abs(n - value) < 1e-9 for n in numbers)):
            problems.append(f"Constraint {index}: value {value} does not appear in “{surface}”.")
        tolerance = constraint.get("tolerance")
        if tolerance is not None and not (isinstance(tolerance, (int, float)) and any(abs(n - tolerance) < 1e-9 for n in numbers)):
            problems.append(f"Constraint {index}: tolerance {tolerance} does not appear in “{surface}”.")
    if checks.values and value is None:
        problems.append(f"Constraint {index}: no value. A limit needs a number; an open value is not filled in.")
    units = {canonical_unit(m.group(0)) for m in UNIT_RE.finditer(surface)} - {None}
    unit = constraint.get("unit")
    if checks.units:
        if unit is not None and not is_canonical_unit(unit):
            problems.append(f"Constraint {index}: “{unit}” is not a recognized unit.")
        elif unit is not None and unit not in units:
            problems.append(f"Constraint {index}: unit {unit} does not appear in “{surface}”.")
        if unit is None and units:
            problems.append(f"Constraint {index}: “{surface}” states a unit but the record has none.")
    if checks.polarity:
        operator = constraint.get("operator")
        range_bound = _is_range(surface, numbers)
        if operator is None and value is not None:
            problems.append(f"Constraint {index}: no operator. The comparison is not stated, so it cannot be checked.")
        for problem in (_polarity_problem(surface, operator, range_bound), _strictness_problem(surface, operator, range_bound)):
            if problem:
                problems.append(f"Constraint {index}: {problem}")
    if checks.values and numeric and isinstance(unit, str):
        celsius = to_absolute_c(value, unit)
        if celsius is not None and celsius < -273.15:
            problems.append(f"Constraint {index}: temperature is below absolute zero.")
    condition = constraint.get("condition")
    if (
        checks.grounding
        and isinstance(condition, str)
        and condition
        and block_text is not None
        and normalize_words(condition) not in normalize_words(block_text[start:end])
    ):
        problems.append(f"Constraint {index}: its condition is not worded as in the source.")
    return problems


def ungrounded_fields(record: dict[str, Any]) -> list[str]:
    """Text fields whose words do not occur in the evidence quote. Inherited subjects come from a neighboring clause.

    A field holding something other than text (possible in unconstrained model output) counts as not grounded.
    """
    quoted = record.get("evidence", {}).get("quoted_text")
    quote = normalize_words(quoted) if isinstance(quoted, str) else ""
    exempt = {"component", "action_or_state"} if INHERITED_FLAGS & set(record.get("quality_flags", [])) else set()
    return [
        f for f in TEXT_FIELDS if record.get(f) and f not in exempt and (not isinstance(record[f], str) or normalize_words(record[f]) not in quote)
    ]


def span_aligned(record: dict[str, Any], block_text: Optional[str]) -> bool:
    """True when the quoted text is exactly the source text at the stated offsets."""
    evidence = record["evidence"]
    start, end = evidence.get("start_char"), evidence.get("end_char")
    if block_text is None or not isinstance(start, int) or not isinstance(end, int) or isinstance(start, bool) or isinstance(end, bool):
        return False  # model output can put anything in an offset slot; it is checked, never coerced
    return 0 <= start < end <= len(block_text) and block_text[start:end] == evidence.get("quoted_text")


def validate_record(record: dict[str, Any], block_text: Optional[str], checks: ValidatorConfig = FULL) -> dict[str, Any]:
    """Run the deterministic checks selected by ``checks``. A failing record is flagged, never repaired."""
    checks_out: list[dict] = []
    if not checks.enabled:
        _check(checks_out, "validation", "Validation", "skipped", "All checks are switched off (ablation).")
        return {"overall": "pass", "schema_status": "not_checked", "source_alignment_status": "not_checked", "checks": checks_out}

    if checks.schema:
        try:
            Requirement.model_validate(record)
            _check(checks_out, "schema", "Schema", "pass", "All fields have the expected types and allowed values.")
        except ValidationError as error:
            first = error.errors()[0]
            _check(checks_out, "schema", "Schema", "fail", f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
            return {"overall": "abstain", "schema_status": "invalid", "source_alignment_status": "not_checked", "checks": checks_out}
    else:
        _check(checks_out, "schema", "Schema", "skipped", "Schema check switched off (ablation).")

    evidence = record["evidence"]
    start, end = evidence.get("start_char"), evidence.get("end_char")
    aligned = isinstance(start, int) and isinstance(end, int) and span_aligned(record, block_text)
    if not checks.span:
        _check(checks_out, "span", "Exact source span", "skipped", "Exact-span check switched off (ablation).")
    elif aligned:
        _check(checks_out, "span", "Exact source span", "pass", f"The quote is identical to source characters {start}–{end}.")
    else:
        _check(checks_out, "span", "Exact source span", "fail", "The quoted text does not occur at the stated offsets.")

    missing = ungrounded_fields(record) if checks.grounding else []
    if not checks.grounding:
        _check(checks_out, "grounding", "Fields worded as in source", "skipped", "Grounding check switched off (ablation).")
    elif missing:
        names = ", ".join(f.replace("_", " ") for f in missing)
        _check(
            checks_out, "grounding", "Fields worded as in source", "fail", f"Not found in the quote: {names}. Values must be copied, not inferred."
        )
    else:
        _check(checks_out, "grounding", "Fields worded as in source", "pass", "Every text field appears in the quoted source.")

    failures: list[str] = []
    bounds = (start, end) if isinstance(start, int) and isinstance(end, int) else (0, 0)
    for index, constraint in enumerate(record.get("constraints") or [], start=1):
        if isinstance(constraint, dict):
            failures += constraint_problems(constraint, index, block_text, bounds[0], bounds[1], checks)
    if checks.values:
        failures += threshold_conflicts([c for c in record.get("constraints") or [] if isinstance(c, dict)])
    if not record.get("constraints"):
        _check(checks_out, "constraints", "Value, unit and operator", "pass", "This record states no numeric limit.")
    elif failures:
        _check(checks_out, "constraints", "Value, unit and operator", "fail", " ".join(failures))
    else:
        _check(checks_out, "constraints", "Value, unit and operator", "pass", "Each value, unit and operator agrees with its quoted words.")

    quote = evidence.get("quoted_text")
    if checks.blocking_flags and isinstance(quote, str) and UNRESOLVED_RE.search(quote):
        _check(
            checks_out,
            "unresolved",
            "Value stated in the source",
            "fail",
            f"The source leaves a value open (“{UNRESOLVED_RE.search(quote).group(0)}”). An expert must resolve it; it is not filled in.",
        )

    flags = record.get("quality_flags", [])
    if flags:
        _check(checks_out, "quality", "Expert attention", "warn", "; ".join(FLAG_TEXT.get(f, f) for f in flags) + ".")
    else:
        _check(checks_out, "quality", "Expert attention", "pass", "No ambiguity patterns were found.")

    failed = any(c["status"] == "fail" for c in checks_out)
    if failed or (checks.blocking_flags and any(f in BLOCKING_FLAGS for f in flags)):
        overall = "abstain"
    elif any(c["status"] == "warn" for c in checks_out):
        overall = "warn"
    else:
        overall = "pass"
    if not checks.span:
        alignment = "not_checked"
    else:
        alignment = "verified" if aligned and not failures and not missing else "failed"
    return {
        "overall": overall,
        "schema_status": "valid" if checks.schema else "not_checked",
        "source_alignment_status": alignment,
        "checks": checks_out,
    }


def count_assertions(record: dict[str, Any], block_text: Optional[str]) -> tuple[int, int]:
    """(field assertions, unsupported ones) for the unsupported-output rate of proposal section 4.8."""
    aligned = span_aligned(record, block_text)
    start, end = record["evidence"].get("start_char"), record["evidence"].get("end_char")
    missing = set(ungrounded_fields(record))
    total = unsupported = 0
    for field in TEXT_FIELDS:
        if record.get(field):
            total += 1
            unsupported += (not aligned) or field in missing
    for index, constraint in enumerate(record.get("constraints") or [], start=1):
        total += 1
        unsupported += (not aligned) or not isinstance(constraint, dict) or bool(constraint_problems(constraint, index, block_text, start, end))
    return total, unsupported
