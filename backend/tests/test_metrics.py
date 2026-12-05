"""Metric tests on tiny hand-made fixtures. Every expected value is derived by hand in the comment next to it."""

import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engireq import store  # noqa: E402
from engireq.api import app  # noqa: E402
from engireq.evaluate import split_metrics  # noqa: E402
from engireq.metrics import (
    add_counts,
    bootstrap_ci,
    brier,
    calibration_counts,
    ece,
    link_counts,
    macro_f1,  # noqa: E402
    match_constraints,
    prf,
    reliability,
    span_iou,
)

client = TestClient(app)


def approx(value):
    return pytest.approx(float(value), abs=1e-12)


# --- detection ------------------------------------------------------------------------------------


def passage(doc, span, label, detected):
    return {"document_id": doc, "span_id": span, "gold_label": label, "detected": detected}


DETECTION = [
    # doc A: tp, tp, fn, fp, tn, tn
    passage("A", "a1", "requirement", True),
    passage("A", "a2", "requirement", True),
    passage("A", "a3", "requirement", False),
    passage("A", "a4", "non_requirement", True),
    passage("A", "a5", "non_requirement", False),
    passage("A", "a6", "non_requirement", False),
    # doc B: tp, fn, tn, tn; one uncertain and one unlabeled passage are left out
    passage("B", "b1", "requirement", True),
    passage("B", "b2", "requirement", False),
    passage("B", "b3", "non_requirement", False),
    passage("B", "b4", "non_requirement", False),
    passage("B", "b5", "uncertain", True),
    passage("B", "b6", None, True),
]


def run_split(passages=DETECTION, records=(), gold=(), blocks=None, threshold=0.5):
    docs = sorted({p["document_id"] for p in passages} | {g["document_id"] for g in gold})
    return split_metrics(docs, list(passages), list(records), list(gold), blocks or {}, {d: d for d in docs}, threshold)


def test_detection_overall_and_per_document():
    result = run_split()["detection"]
    # Totals: tp = 3, fp = 1, fn = 2, tn = 4.
    assert result["confusion"] == {"tp": 3, "fp": 1, "fn": 2, "tn": 4}
    assert result["labeled"] == 10 and result["uncertain_excluded"] == 1
    m = result["metrics"]
    assert m["precision"]["value"] == approx(Fraction(3, 4))  # 3 / (3 + 1)
    assert m["recall"]["value"] == approx(Fraction(3, 5))  # 3 / (3 + 2)
    assert m["f1"]["value"] == approx(Fraction(2, 3))  # 2 * 0.75 * 0.6 / 1.35
    # Negative class: P = tn/(tn+fn) = 4/6, R = tn/(tn+fp) = 4/5, F1 = 8/11. Macro = (2/3 + 8/11) / 2 = 23/33.
    assert m["macro_f1"]["value"] == approx(Fraction(23, 33))

    by_doc = {d["document_id"]: d["detection"] for d in run_split()["by_document"]}
    # A: tp 2, fp 1, fn 1 -> P = R = F1 = 2/3. B: tp 1, fp 0, fn 1 -> P = 1, R = 1/2, F1 = 2/3.
    assert by_doc["A"]["precision"] == approx(Fraction(2, 3)) and by_doc["A"]["recall"] == approx(Fraction(2, 3))
    assert by_doc["B"]["precision"] == 1.0 and by_doc["B"]["recall"] == 0.5 and by_doc["B"]["f1"] == approx(Fraction(2, 3))


def test_macro_f1_from_counts():
    assert macro_f1({"tp": 3, "fp": 1, "fn": 2, "tn": 4}) == approx(Fraction(23, 33))


def test_no_labels_gives_no_numbers():
    result = run_split([passage("A", "a1", None, True), passage("A", "a2", "uncertain", False)])
    assert result["detection"]["status"] == "no_labels" and result["detection"]["metrics"] is None
    assert result["constraints"]["status"] == "no_gold" and result["constraints"]["metrics"] is None
    assert result["source_link"]["status"] == "no_gold" and result["source_link"]["metrics"] is None
    assert result["unsupported"]["status"] == "no_records" and result["unsupported"]["metrics"] is None
    assert result["by_document"][0]["detection"] is None


def test_prf_zero_denominators():
    assert prf(0, 0, 0) == {"precision": None, "recall": None, "f1": None}
    assert prf(0, 2, 2)["f1"] == 0.0


# --- numeric constraints --------------------------------------------------------------------------


def c(operator, value, unit, condition=None):
    return {"operator": operator, "value": value, "unit": unit, "condition": condition}


def test_reversed_operator_is_an_error_even_when_the_number_matches():
    gold = [c("<=", 60, "degC", "During continuous discharge"), c(">=", 5, "kg")]
    predicted = [
        c(">=", 60, "degC", "during continuous discharge"),  # same number, unit, condition; reversed operator
        c(">=", 5, "kg"),  # exact
        c("<=", 2, "s"),
    ]  # not in gold
    counts = match_constraints(gold, predicted)
    # tp = 1, fp = 3 - 1 = 2, fn = 2 - 1 = 1; one of the misses is a reversed operator.
    assert counts == {"tp": 1, "fp": 2, "fn": 1, "reversed_operator": 1}
    # P = 1/3, R = 1/2, F1 = 2 * (1/6) / (5/6) = 2/5.
    assert prf(1, 2, 1) == {"precision": approx(Fraction(1, 3)), "recall": 0.5, "f1": approx(Fraction(2, 5))}


def test_strict_inequality_differs_from_inclusive():
    assert match_constraints([c("<=", 60, "degC")], [c("<", 60, "degC")]) == {"tp": 0, "fp": 1, "fn": 1, "reversed_operator": 0}


def test_condition_unit_and_value_must_all_match():
    assert match_constraints([c("<=", 60, "degC", "During discharge")], [c("<=", 60, "degC")])["tp"] == 0
    assert match_constraints([c("<=", 60, "degC")], [c("<=", 60, "degF")])["tp"] == 0
    assert match_constraints([c("<=", 60, "degC")], [c("<=", 60.5, "degC")])["tp"] == 0
    # Condition wording is compared ignoring case, hyphens, spacing and outer punctuation.
    assert match_constraints([c("<=", 60, "degC", "During continuous-discharge.")], [c("<=", 60.0, "degC", "during continuous discharge")])["tp"] == 1


def test_duplicate_constraints_match_one_to_one():
    # Two identical predictions, one gold: tp = 1, fp = 1.
    assert match_constraints([c(">=", 5, "kg")], [c(">=", 5, "kg"), c(">=", 5, "kg")]) == {"tp": 1, "fp": 1, "fn": 0, "reversed_operator": 0}


# --- source links ---------------------------------------------------------------------------------


def test_span_iou_by_hand():
    assert span_iou(("b1", 10, 20), ("b1", 15, 25)) == approx(Fraction(5, 15))  # overlap 5, union 15
    assert span_iou(("b1", 0, 10), ("b1", 0, 10)) == 1.0
    assert span_iou(("b1", 0, 10), ("b2", 0, 10)) == 0.0  # different blocks never overlap


def test_link_threshold_is_inclusive_and_matching_is_one_to_one():
    gold = [("b1", 0, 10), ("b1", 20, 40)]
    predicted = [
        ("b1", 0, 5),  # IoU 5/10 = 0.5 with the first gold span
        ("b1", 25, 45),
    ]  # overlap 15, union 25 -> IoU 0.6 with the second
    assert link_counts(gold, predicted, 0.5) == {"linked": 2, "gold": 2, "predicted": 2}
    assert link_counts(gold, predicted, 0.6)["linked"] == 1  # 0.5 < 0.6
    # Two predictions on one gold span: only one can be linked, so accuracy 1/1 and precision 1/2.
    assert link_counts([("b1", 0, 10)], [("b1", 0, 10), ("b1", 0, 9)], 0.5) == {"linked": 1, "gold": 1, "predicted": 2}


# --- bootstrap ------------------------------------------------------------------------------------


def f1_of(counts):
    return prf(counts["tp"], counts["fp"], counts["fn"])["f1"]


def test_bootstrap_needs_two_documents():
    assert bootstrap_ci([{"tp": 1, "fp": 0, "fn": 0}], f1_of) is None


def test_bootstrap_of_identical_documents_is_a_point():
    rows = [{"tp": 2, "fp": 1, "fn": 1}] * 3
    assert bootstrap_ci(rows, f1_of) == [approx(Fraction(2, 3)), approx(Fraction(2, 3))]


def test_bootstrap_resamples_whole_documents():
    # Document X has F1 1 (tp 1), document Y has F1 0 (fn 1). The possible resamples are XX -> 1, XY -> 2/3, YY -> 0,
    # with probabilities 1/4, 1/2, 1/4. With 2000 resamples, the 2.5th percentile is 0 and the 97.5th is 1.
    assert bootstrap_ci([{"tp": 1, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 1}], f1_of) == [0.0, 1.0]


def test_bootstrap_skips_undefined_values():
    assert bootstrap_ci([{"tp": 0, "fp": 0, "fn": 0}] * 2, f1_of) is None


# --- calibration ----------------------------------------------------------------------------------


def test_calibration_by_hand():
    # Bins of width 0.1: 0.05 -> bin 0, 0.15 -> bin 1, 0.85 -> bin 8, 0.95 -> bin 9; one passage each.
    # |rate - mean score| per bin: |0 - 0.05| = 0.05, |0 - 0.15| = 0.15, |0 - 0.85| = 0.85, |1 - 0.95| = 0.05.
    # ECE = (0.05 + 0.15 + 0.85 + 0.05) / 4 = 0.275.
    # Brier = (0.05² + 0.15² + 0.85² + 0.05²) / 4 = (0.0025 + 0.0225 + 0.7225 + 0.0025) / 4 = 0.1875.
    counts = calibration_counts([0.05, 0.15, 0.95, 0.85], [False, False, True, False])
    assert ece(counts) == approx(0.275)
    assert brier(counts) == approx(0.1875)
    table = reliability(counts)
    assert [row["count"] for row in table] == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    assert table[8]["mean_score"] == approx(0.85) and table[8]["requirement_rate"] == 0.0
    assert table[2]["mean_score"] is None  # empty bin: no number


def test_calibration_edge_cases():
    perfect = calibration_counts([0.0, 0.0, 1.0, 1.0], [False, False, True, True])
    assert ece(perfect) == 0.0 and brier(perfect) == 0.0
    assert calibration_counts([1.0], [True])["n9"] == 1  # a score of exactly 1.0 falls in the last bin
    assert ece(calibration_counts([], [])) is None and brier(calibration_counts([], [])) is None


def test_calibration_counts_add_across_documents():
    # Summing per-document counts gives the same ECE as computing on the pooled scores, so the bootstrap is valid.
    a = calibration_counts([0.05, 0.95], [False, True])
    b = calibration_counts([0.15, 0.85], [False, False])
    pooled = calibration_counts([0.05, 0.95, 0.15, 0.85], [False, True, False, False])
    summed = add_counts([a, b], a.keys())
    assert ece(summed) == approx(ece(pooled)) and brier(summed) == approx(brier(pooled))


# --- constraints, links and unsupported output inside split_metrics -------------------------------

BLOCK = "The pump shall start. The case temperature shall not exceed 60 degC."
# "The pump shall start." is [0, 21). The second sentence is [22, 68).


def record(doc, span, start, end, component, action, constraints):
    return {
        "document_id": doc,
        "span_id": span,
        "component": component,
        "action_or_state": action,
        "condition": None,
        "exception": None,
        "quality_flags": [],
        "constraints": constraints,
        "evidence": {"block_id": "b1", "start_char": start, "end_char": end, "quoted_text": BLOCK[start:end]},
    }


def test_split_metrics_constraints_links_and_unsupported():
    passages = [passage("A", "s1", "requirement", True), passage("A", "s2", "requirement", True)]
    gold = [
        {"document_id": "A", "span_id": "s1", "block_id": "b1", "start_char": 0, "end_char": 21, "constraints": []},
        {"document_id": "A", "span_id": "s2", "block_id": "b1", "start_char": 22, "end_char": 68, "constraints": [c("<=", 60, "degC")]},
    ]
    records = [
        # s1: span exact (IoU 1); fields "pump" (in the quote) and "stop" (not in the quote) -> 2 assertions, 1 unsupported.
        record("A", "s1", 0, 21, "pump", "stop", []),
        # s2: span [22, 40) against gold [22, 68): IoU 18/46 < 0.5, not linked. Its constraint has no source offsets and
        # its operator is reversed, so the constraint assertion is unsupported -> 1 assertion (component), 1 constraint.
        record(
            "A",
            "s2",
            22,
            40,
            "case",
            None,
            [
                {
                    **c(">=", 60, "degC"),
                    "surface_text": "not exceed 60 degC",
                    "start_char": None,
                    "end_char": None,
                    "parameter": None,
                    "tolerance": None,
                }
            ],
        ),
    ]
    result = run_split(passages, records, gold, {("A", "b1"): BLOCK})

    # Constraints: gold 1, predicted 1, reversed -> tp 0, fp 1, fn 1.
    assert result["constraints"]["counts"] == {"tp": 0, "fp": 1, "fn": 1, "reversed_operator": 1}
    assert result["constraints"]["metrics"]["f1"]["value"] == 0.0
    # Source links: 1 of 2 gold requirements linked; 1 of 2 predictions linked.
    assert result["source_link"]["counts"] == {"linked": 1, "gold": 2, "predicted": 2}
    assert result["source_link"]["metrics"]["accuracy"]["value"] == 0.5
    assert result["source_link"]["metrics"]["accuracy"]["ci95"] is None  # one document only
    # Unsupported: s1 gives 2 assertions (1 unsupported); s2 gives component "case" (supported) + 1 constraint
    # (unsupported, reversed operator and no offsets) -> 4 assertions, 2 unsupported, rate 1/2.
    assert result["unsupported"]["counts"] == {"assertions": 4, "unsupported": 2}
    assert result["unsupported"]["metrics"]["rate"]["value"] == 0.5


def test_gold_on_a_passage_not_labeled_requirement_is_ignored():
    passages = [passage("A", "s1", "non_requirement", False)]
    gold = [{"document_id": "A", "span_id": "s1", "block_id": "b1", "start_char": 0, "end_char": 21, "constraints": []}]
    result = run_split(passages, [], gold)
    assert result["constraints"]["status"] == "no_gold" and result["source_link"]["status"] == "no_gold"


# --- gold annotation API, end to end --------------------------------------------------------------


def test_gold_api_and_partition_metrics():
    document = client.post("/api/documents/sample").json()["document"]
    doc_id = document["id"]
    try:
        records = client.get(f"/api/documents/{doc_id}/records").json()
        target = next(r for r in records if "shall not exceed 60" in r["record"]["evidence"]["quoted_text"])
        span = target["record"]["span_id"]
        in_span = [r["record"] for r in records if r["record"]["span_id"] == span]
        quote = target["record"]["evidence"]["quoted_text"]

        assert client.post(f"/api/passages/{span}/gold", json={"quote": quote}).status_code == 409  # not labeled yet
        client.put(f"/api/passages/{span}/label", json={"label": "requirement"})
        assert client.post(f"/api/passages/{span}/gold", json={"quote": "words that are not there"}).status_code == 422
        assert (
            client.post(
                f"/api/passages/{span}/gold", json={"quote": quote, "constraints": [{"operator": "<=", "value": 1, "unit": "parsecs"}]}
            ).status_code
            == 422
        )

        created = []
        for rec in in_span:  # gold copied from the B0 output, so every metric for this passage is exactly 1
            body = {
                "quote": rec["evidence"]["quoted_text"],
                "annotator": "t",
                "constraints": [{k: con[k] for k in ("operator", "value", "unit", "condition")} for con in rec["constraints"]],
            }
            response = client.post(f"/api/passages/{span}/gold", json=body)
            assert response.status_code == 201
            created.append(response.json())
        assert all(g["start_char"] == rec["evidence"]["start_char"] for g, rec in zip(created, in_span, strict=False))
        store.set_partition(doc_id, "validation")  # stands in for a split manifest

        dev = client.get("/api/evaluation").json()["by_partition"]["partitions"]["validation"]
        n_constraints = sum(len(rec["constraints"]) for rec in in_span)
        assert dev["source_link"]["counts"] == {"linked": len(in_span), "gold": len(in_span), "predicted": len(in_span)}
        assert dev["constraints"]["counts"] == {"tp": n_constraints, "fp": 0, "fn": 0, "reversed_operator": 0}
        assert dev["detection"]["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 0}

        # Reverse the operator of the first gold constraint: one exact match becomes one fp, one fn and one reversal.
        first = next(g for g in created if g["constraints"])
        flipped = [{**first["constraints"][0], "operator": ">=" if first["constraints"][0]["operator"] in ("<", "<=") else "<="}] + first[
            "constraints"
        ][1:]
        assert client.put(f"/api/gold/{first['id']}", json={"quote": first["quoted_text"], "constraints": flipped}).status_code == 200
        dev = client.get("/api/evaluation").json()["by_partition"]["partitions"]["validation"]
        assert dev["constraints"]["counts"] == {"tp": n_constraints - 1, "fp": 1, "fn": 1, "reversed_operator": 1}

        assert client.delete(f"/api/gold/{first['id']}").status_code == 204
        assert len(client.get(f"/api/documents/{doc_id}/gold").json()) == len(created) - 1
    finally:
        client.delete(f"/api/documents/{doc_id}")
    assert store.list_gold(doc_id) == []  # gold rows go with their document
