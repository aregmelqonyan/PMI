"""Regression tests for the hardened B0 rules and source validator: one test per handled case.

Each B0 case states what the rules must extract. Every extracted record must also quote the raw source exactly at
its offsets. Cases the rules still get wrong are marked ``xfail(strict=True)`` with the reason, so they are reported
on every run, and a fix makes them fail loudly until the marker is removed. These are synthetic sentences written
with the rules: they guard behaviour and are not an accuracy result.
"""

import copy
import os
import sys
import tempfile
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from engireq.pipeline import analyze_text  # noqa: E402
from engireq.validate import validate_record  # noqa: E402

OK, ABSTAIN, UNRESOLVED = "ok", "abstain", "unresolved"


def case(text, records, constraints=(), outcome=OK, flags=(), requirement=None):
    """records: expected record count. constraints: (operator, value, unit) tuples. outcome: what the validator says."""
    return pytest.param(text, records, list(constraints), outcome, set(flags), records > 0 if requirement is None else requirement, id=text[:60])


B0_CASES = [
    # negation
    case("The case temperature shall not exceed 60 °C.", 1, [("<=", 60, "degC")]),
    case("The current shall be not more than 2 A.", 1, [("<=", 2, "A")]),
    case("The voltage shall not be greater than 5 V.", 1, [("<=", 5, "V")]),
    case("The gap shall not be less than 10 mm.", 1, [(">=", 10, "mm")]),
    case("The temperature shall not fall below 10 °C.", 1, [(">=", 10, "degC")]),
    case("The voltage shall not to exceed 5 V.", 1, [("<=", 5, "V")]),
    case("The valve must not leak.", 1),
    # operators, words and symbols, inclusive and strict
    case("The flow shall be at least 5 L/min.", 1, [(">=", 5, "L/min")]),
    case("The wall thickness shall be no less than 3 mm.", 1, [(">=", 3, "mm")]),
    case("The ripple shall be no more than 5 %.", 1, [("<=", 5, "%")]),
    case("The voltage shall be at most 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be up to 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be a maximum of 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be max. 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be less than or equal to 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be greater than or equal to 5 V.", 1, [(">=", 5, "V")]),
    case("The voltage shall exceed 5 V.", 1, [(">", 5, "V")]),
    case("The cycle shall last less than 5 min.", 1, [("<", 5, "min")]),
    case("The voltage shall be < 5 V.", 1, [("<", 5, "V")]),
    case("The voltage shall be <= 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be ≤ 5 V.", 1, [("<=", 5, "V")]),
    case("The voltage shall be ≥5V.", 1, [(">=", 5, "V")]),
    case("The pressure shall be > 2 bar.", 1, [(">", 2, "bar")]),
    case("The pressure shall be >= 2 bar.", 1, [(">=", 2, "bar")]),
    case("The output voltage shall be 24 V ± 0.5 V.", 1, [("=", 24, "V")]),
    # comparator after the quantity
    case("The voltage shall be 5 V or less.", 1, [("<=", 5, "V")]),
    case("The gap shall be 10 mm or more.", 1, [(">=", 10, "mm")]),
    case("The voltage shall be 5 V maximum.", 1, [("<=", 5, "V")]),
    case("The wall shall be 2 mm min.", 1, [(">=", 2, "mm")]),
    # ranges
    case("The operating temperature shall be between -40 °C and 85 °C.", 1, [(">=", -40, "degC"), ("<=", 85, "degC")]),
    case("The temperature shall be between –40 °C and +85 °C.", 1, [(">=", -40, "degC"), ("<=", 85, "degC")]),
    case("The temperature shall be between −40 and +85 °C.", 1, [(">=", -40, "degC"), ("<=", 85, "degC")]),
    case("The temperature shall be −40 °C to +85 °C.", 1, [(">=", -40, "degC"), ("<=", 85, "degC")]),
    case("The supply voltage shall be 24–28 V.", 1, [(">=", 24, "V"), ("<=", 28, "V")]),
    case("The supply voltage shall be from 24 V to 28 V.", 1, [(">=", 24, "V"), ("<=", 28, "V")]),
    case("The length shall be at least 10 and at most 20 mm.", 1, [(">=", 10, "mm"), ("<=", 20, "mm")]),
    case("The voltage shall be less than 5 V but greater than 1 V.", 1, [("<", 5, "V"), (">", 1, "V")]),
    # decimal commas and digit grouping
    case("The mass shall not exceed 2,5 kg.", 1, [("<=", 2.5, "kg")], flags={"decimal_comma"}),
    case("The delay shall not exceed 0,5 s.", 1, [("<=", 0.5, "s")], flags={"decimal_comma"}),
    case("The delay shall be ≤0,5 s.", 1, [("<=", 0.5, "s")], flags={"decimal_comma"}),
    case("The service life shall be at least 1,000 h.", 1, [(">=", 1000, "h")]),
    case("The pressure shall not exceed 1.000,5 Pa.", 1, [("<=", 1000.5, "Pa")], flags={"decimal_comma"}),
    case("The pressure shall not exceed 1.000 Pa.", 1, [("<=", 1.0, "Pa")], flags={"ambiguous_number"}),
    # minus signs
    case("The coolant temperature shall be at least −20 °C.", 1, [(">=", -20, "degC")]),
    case("The coolant temperature shall be at least -20 °C.", 1, [(">=", -20, "degC")]),
    # compound and prefixed units
    case("The flow rate shall be at least 5 m³/h.", 1, [(">=", 5, "m3/h")]),
    case("The density shall not exceed 3 kg/m³.", 1, [("<=", 3, "kg/m3")]),
    case("The acceleration shall not exceed 9.81 m/s².", 1, [("<=", 9.81, "m/s2")]),
    case("The torque shall not exceed 10 N·m.", 1, [("<=", 10, "N.m")]),
    case("The speed shall not exceed 10 km/h.", 1, [("<=", 10, "km/h")]),
    case("The speed shall not exceed 3000 rpm.", 1, [("<=", 3000, "rpm")]),
    case("The pressure shall not exceed 1 MPa.", 1, [("<=", 1, "MPa")]),
    case("The current shall not exceed 500 mA.", 1, [("<=", 500, "mA")]),
    # temperature scales
    case("The housing temperature shall not exceed 140 °F.", 1, [("<=", 140, "degF")]),
    case("The detector temperature shall be at least 250 K.", 1, [(">=", 250, "K")]),
    case("The temperature shall not exceed 60°C.", 1, [("<=", 60, "degC")]),
    case("The temperature shall not exceed 60 degrees Celsius.", 1, [("<=", 60, "degC")]),
    case("The temperature shall not exceed 60 deg C.", 1, [("<=", 60, "degC")]),
    case("The temperature shall be at least -500 °F.", 1, [(">=", -500, "degF")], outcome=ABSTAIN),  # below absolute zero
    # non-binding wording
    case("The pump should deliver at least 5 L/min.", 0),
    case("The operator may override the alarm.", 0),
    case("It is recommended that the pump deliver 5 L/min.", 0),
    case("The housing can be opened with a standard tool.", 0),
    # two obligations in one sentence
    case("The relay shall open within 50 ms, and the indicator shall illuminate within 2 s.", 2, [("<=", 50, "ms"), ("<=", 2, "s")]),
    case("The relay shall open within 50 ms; the indicator shall illuminate within 2 s.", 2, [("<=", 50, "ms"), ("<=", 2, "s")]),
    case("The valve shall close and the pump shall stop.", 2),
    case("The valve shall close within 2 s and shall remain closed for at least 10 s.", 2, [("<=", 2, "s"), (">=", 10, "s")]),
    case("The mass shall not exceed 2.5 kg, and the volume shall not exceed 3 L.", 2, [("<=", 2.5, "kg"), ("<=", 3, "L")]),
    # implicit limits
    case("Maximum allowable load: 150 N", 1, [("<=", 150, "N")], flags={"implicit_requirement"}),
    case("Minimum wall thickness: 2 mm", 1, [(">=", 2, "mm")], flags={"implicit_requirement"}),
    case("Max. operating pressure: 10 bar", 1, [("<=", 10, "bar")], flags={"implicit_requirement"}),
    case("Maximum allowable load = 150 N", 1, [("<=", 150, "N")], flags={"implicit_requirement"}),
    # unresolved values: held for an expert, never given a number
    case("The heater power shall be TBD W.", 1, outcome=UNRESOLVED),
    case("The response time shall be TBR.", 1, outcome=UNRESOLVED),
    case("The heater power shall be [TBD] W.", 1, outcome=UNRESOLVED),
    case("The response time shall be to be determined.", 1, outcome=UNRESOLVED),
    case("The voltage shall not exceed X V.", 1, outcome=UNRESOLVED),
    case("The gap shall be [value] mm.", 1, outcome=UNRESOLVED),
    # quoted examples, notes and headings are not requirements
    case('The word "shall" indicates a mandatory requirement.', 0),
    case("“Shall” denotes a mandatory requirement.", 0),
    case('The term "must" is used for legal obligations.', 0),
    case('For example, "The valve shall close within 2 s."', 0),
    case("Example: The valve shall close within 2 s.", 0),
    case("Example 2: The pump shall stop within 5 s.", 0),
    case("e.g. the valve shall close within 2 s.", 0),
    case("Note: The valve shall close within 2 s in the test setup.", 0),
    case("4.2 Thermal Requirements", 0),
    case("THERMAL REQUIREMENTS", 0),
    case("3 REQUIREMENTS", 0),
    case("Appendix A Test Requirements", 0),
    case("Section 4.2 Thermal Requirements", 0),
    case("4.2.1 The battery shall be replaceable.", 1),
]

# Still wrong. Each is reported as an expected failure until the rules handle it.
KNOWN_FAILURES = [
    pytest.param(
        "The voltage is not to exceed 5 V.",
        1,
        [("<=", 5, "V")],
        OK,
        set(),
        True,
        id="obligation without a modal verb ('is not to')",
        marks=pytest.mark.xfail(strict=True, reason="B0 only treats shall/must/is required to as binding"),
    ),
    pytest.param(
        "Operating temperature: -40 °C to 85 °C",
        1,
        [(">=", -40, "degC"), ("<=", 85, "degC")],
        OK,
        set(),
        True,
        id="implicit range line without a maximum/minimum keyword",
        marks=pytest.mark.xfail(strict=True, reason="implicit limits need a leading Maximum/Minimum keyword"),
    ),
    pytest.param(
        "Load (max): 150 N",
        1,
        [("<=", 150, "N")],
        OK,
        set(),
        True,
        id="implicit limit with the keyword after the name",
        marks=pytest.mark.xfail(strict=True, reason="implicit limits need a leading Maximum/Minimum keyword"),
    ),
]


def _rounded(constraints):
    return sorted(((o, round(float(v), 6), u) for o, v, u in constraints), key=str)


@pytest.mark.parametrize("text, records, constraints, outcome, flags, requirement", B0_CASES + KNOWN_FAILURES)
def test_b0_case(text, records, constraints, outcome, flags, requirement):
    result = analyze_text(text)
    source = result["source"]
    assert any(p["detected"] for p in result["passages"]) is requirement
    assert len(result["records"]) == records
    got = [(c["operator"], c["value"], c["unit"]) for r in result["records"] for c in r["record"]["constraints"]]

    for item in result["records"]:  # every record quotes the raw source exactly at its offsets
        evidence = item["record"]["evidence"]
        assert source[evidence["start_char"] : evidence["end_char"]] == evidence["quoted_text"]
        for c in item["record"]["constraints"]:
            assert source[c["start_char"] : c["end_char"]] == c["surface_text"]
    record_flags = {f for r in result["records"] for f in r["record"]["quality_flags"]}
    assert flags <= record_flags
    outcomes = [r["validation"]["overall"] for r in result["records"]]

    if outcome == UNRESOLVED:
        assert "tbd_value" in record_flags and outcomes and all(o == "abstain" for o in outcomes)
        assert all(value is None for _, value, _ in got) or got == []  # no number is ever invented
        return
    assert _rounded([g for g in got if g[1] is not None]) == _rounded(constraints)
    if outcome == ABSTAIN:
        assert outcomes and all(o == "abstain" for o in outcomes)
    else:
        assert "abstain" not in outcomes, [r["validation"]["checks"] for r in result["records"]]


def test_shared_unit_is_traced():
    record = analyze_text("The length shall be at least 10 and at most 20 mm.")["records"][0]["record"]
    assert any("shared with the first" in t for t in record["trace"])
    assert "undefined_unit" not in record["quality_flags"]


# --- validator: one corruption at a time, each must be rejected and never repaired -----------------


def _record(text, index=0):
    result = analyze_text(text)
    return result["source"], result["records"][index]["record"]


def _rejects(text, mutate, failing_check):
    source, record = _record(text)
    assert validate_record(record, source)["overall"] != "abstain"  # the uncorrupted record is accepted
    corrupted = copy.deepcopy(record)
    mutate(corrupted)
    snapshot = copy.deepcopy(corrupted)
    outcome = validate_record(corrupted, source)
    assert corrupted == snapshot  # the validator never changes the record
    assert outcome["overall"] == "abstain"
    assert any(c["id"] == failing_check and c["status"] == "fail" for c in outcome["checks"]), outcome["checks"]


def _set(**changes):
    return lambda record: record["constraints"][0].update(changes)


MASS = "The mass shall not exceed 2,5 kg."
VALIDATOR_CASES = [
    ("illegal operator symbol ≤", MASS, _set(operator="≤"), "schema"),
    ("illegal operator =<", MASS, _set(operator="=<"), "schema"),
    ("missing operator", MASS, _set(operator=None), "constraints"),
    ("missing value", MASS, _set(value=None), "constraints"),
    ("reversed operator", MASS, _set(operator=">="), "constraints"),
    ("strict operator for inclusive wording", MASS, _set(operator="<"), "constraints"),
    ("unit not canonical (kilograms)", MASS, _set(unit="kilograms"), "constraints"),
    ("unknown unit (lbs)", MASS, _set(unit="lbs"), "constraints"),
    ("missing unit", MASS, _set(unit=None), "constraints"),
    ("unit of another quantity", MASS, _set(unit="degC"), "constraints"),
    ("decimal comma misread (25)", MASS, _set(value=25), "constraints"),
    ("sign changed", MASS, _set(value=-2.5), "constraints"),
    ("value converted to grams, unit kept", MASS, _set(value=2500), "constraints"),
    ("value and unit converted to grams", MASS, _set(value=2500, unit="g"), "constraints"),
    ("tolerance not in the text", MASS, _set(tolerance=0.1), "constraints"),
    ("constraint offsets shifted", MASS, lambda r: r["constraints"][0].update(start_char=r["constraints"][0]["start_char"] + 1), "constraints"),
    ("constraint words altered", MASS, _set(surface_text="not exceed 25 kg"), "constraints"),
    ("evidence offsets shifted", MASS, lambda r: r["evidence"].update(start_char=r["evidence"]["start_char"] + 1), "span"),
    ("evidence quote altered", MASS, lambda r: r["evidence"].update(quoted_text=r["evidence"]["quoted_text"].replace("2,5", "2.5")), "span"),
    ("field not worded as in the source", MASS, lambda r: r.update(component="aluminium housing"), "grounding"),
    ("sign dropped from a negative value", "The coolant temperature shall be at least −20 °C.", _set(value=20), "constraints"),
    ("Fahrenheit converted to Celsius", "The housing temperature shall not exceed 140 °F.", _set(value=60, unit="degC"), "constraints"),
    ("Celsius relabelled as kelvin", "The case temperature shall not exceed 60 °C.", _set(unit="K"), "constraints"),
    ("inclusive operator for strict wording", "The voltage shall be less than 5 V.", _set(operator="<="), "constraints"),
    ("strict symbol < replaced by <=", "The voltage shall be < 5 V.", _set(operator="<="), "constraints"),
    ("inclusive symbol ≤ replaced by <", "The voltage shall be ≤ 5 V.", _set(operator="<"), "constraints"),
    ("lower bound turned strict", "The flow shall be at least 5 L/min.", _set(operator=">"), "constraints"),
    ("postfix 'or less' read as equality", "The voltage shall be 5 V or less.", _set(operator="="), "constraints"),
    ("postfix 'maximum' reversed", "The voltage shall be 5 V maximum.", _set(operator=">="), "constraints"),
    ("implicit maximum reversed", "Maximum allowable load: 150 N", _set(operator=">="), "constraints"),
    ("decimal grouping misread (1000.5 as 1.0005)", "The pressure shall not exceed 1.000,5 Pa.", _set(value=1.0005), "constraints"),
]


@pytest.mark.parametrize("name, text, mutate, failing_check", VALIDATOR_CASES, ids=[c[0] for c in VALIDATOR_CASES])
def test_validator_rejects(name, text, mutate, failing_check):
    _rejects(text, mutate, failing_check)


def test_validator_detects_swapped_range_bounds_without_the_extractor_flag():
    source, record = _record("The supply voltage shall be from 24 V to 28 V.")
    record["quality_flags"] = []
    record["constraints"][0]["value"], record["constraints"][1]["value"] = 28, 24  # >= 28 and <= 24
    outcome = validate_record(record, source)
    assert outcome["overall"] == "abstain" and "Lower bound 28 is above upper bound 24" in str(outcome["checks"])


def test_validator_detects_unresolved_values_without_the_extractor_flag():
    for text in ("The heater power shall be TBD W.", "The voltage shall not exceed X V.", "The response time shall be to be determined."):
        source, record = _record(text)
        record["quality_flags"] = []
        outcome = validate_record(record, source)
        assert outcome["overall"] == "abstain" and any(c["id"] == "unresolved" and c["status"] == "fail" for c in outcome["checks"])


def test_trailing_minutes_are_not_read_as_minimum():
    source, record = _record("The cycle shall last less than 5 min.")
    assert validate_record(record, source)["overall"] == "pass"


def test_placeholder_lookalikes_are_not_unresolved():
    for text in ("The connector shall be of type A.", "The interface shall comply with [1].", "The device shall survive N cycles."):
        assert "tbd_value" not in {f for r in analyze_text(text)["records"] for f in r["record"]["quality_flags"]}
