"""Tests for the shared method interface and B1. They use a temporary data directory, never backend/data."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engireq import b1 as b1_cli  # noqa: E402
from engireq import config, store  # noqa: E402
from engireq.api import app  # noqa: E402
from engireq.methods import PassageDecision, b1_tfidf, detector_records  # noqa: E402
from engireq.methods.dataset import LabeledPassage, too_few_labels, training_set, validation_set  # noqa: E402
from engireq.pipeline import analyze_text  # noqa: E402
from engireq.sample import build_sample_pdf  # noqa: E402
from engireq.schema import Requirement  # noqa: E402
from engireq.validate import span_aligned  # noqa: E402

client = TestClient(app)
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "regression.json"


def fixture_split(synthetic=False, train_documents=4):
    """Regression sentences over fake documents: documents 0..train_documents-1 are train, document 4 is validation.

    Only exercises the code path; never a result. The fixture is small, so wiring tests lower the label minimums.
    """
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))  # 27 requirement, 11 not
    rows = [
        LabeledPassage(
            f"fake:{i:03d}", f"doc_fake{i % 5}", "train" if i % 5 < train_documents else "validation", synthetic, c["text"], c["is_requirement"]
        )
        for i, c in enumerate(cases)
        if i % 5 < train_documents or i % 5 == 4
    ]
    return [p for p in rows if p.partition == "train"], [p for p in rows if p.partition == "validation"]


@pytest.fixture
def small_minimums(monkeypatch):
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 2)
    monkeypatch.setattr(config, "B1_MIN_VALIDATION_LABELS_PER_CLASS", 1)


@pytest.fixture(autouse=True)
def clean_model_dir():
    shutil.rmtree(b1_tfidf.MODEL_DIR, ignore_errors=True)
    b1_tfidf._cache["key"] = None
    yield
    shutil.rmtree(b1_tfidf.MODEL_DIR, ignore_errors=True)
    b1_tfidf._cache["key"] = None


@pytest.fixture
def real_document():
    """The sample PDF uploaded as an ordinary (non-synthetic) document."""
    response = client.post("/api/documents", files={"file": ("spec.pdf", build_sample_pdf(), "application/pdf")})
    document = response.json()["document"]
    yield document
    client.delete(f"/api/documents/{document['id']}")


# --- training rules -----------------------------------------------------------------------------


def test_b1_refuses_test_passages(small_minimums):
    train, validation = fixture_split()
    with pytest.raises(ValueError, match="only train documents"):
        b1_tfidf.train(train + [LabeledPassage("x", "doc_t", "test", False, "The valve shall close.", True)], validation)
    with pytest.raises(ValueError, match="only validation documents"):
        b1_tfidf.train(train, validation + [LabeledPassage("x", "doc_t", "test", False, "The valve shall close.", True)])


def test_b1_refuses_synthetic_documents(small_minimums):
    with pytest.raises(ValueError, match="real gold labels only"):
        b1_tfidf.train(*fixture_split(synthetic=True))


def test_b1_stops_with_too_few_labels():
    # Real minimums: 10 per class in train, 3 per class in validation. The fixture has too few non-requirements.
    with pytest.raises(ValueError, match="Train split: Too few real gold labels"):
        b1_tfidf.train(*fixture_split())
    assert too_few_labels(10, 10, 2) is None and "need at least 2" in too_few_labels(10, 10, 1)


def test_b1_chooses_settings_on_validation_only(small_minimums):
    train, validation = fixture_split()
    _, run_config, snapshot = b1_tfidf.train(train, validation)
    chosen = run_config["chosen"]
    assert chosen["features"] in b1_tfidf.FEATURE_SETS and chosen["C"] in b1_tfidf.C_GRID and chosen["threshold"] in b1_tfidf.THRESHOLD_GRID
    assert len(run_config["grid"]) == len(b1_tfidf.FEATURE_SETS) * len(b1_tfidf.C_GRID) * len(b1_tfidf.THRESHOLD_GRID)
    assert chosen["cv_f1"] == max(row["f1"] for row in run_config["grid"])
    assert set(snapshot["training_labels"]) == {p.span_id for p in train}
    assert set(snapshot["validation_scores"]) == {p.span_id for p in validation}
    assert run_config["training"]["documents"] == sorted({p.document_id for p in train})
    assert run_config["selection"]["documents"] == sorted({p.document_id for p in validation})


def test_b1_run_is_reproducible_and_manifest_is_checked(small_minimums):
    train, validation = fixture_split()
    model, run_config, snapshot = b1_tfidf.train(train, validation)
    manifest = b1_tfidf.save(model, run_config, snapshot)
    again_model, again_config, again_snapshot = b1_tfidf.train(train, validation)
    assert again_config == run_config and again_snapshot == snapshot  # same data and settings give the same run
    texts = [p.text for p in train]
    assert again_model.predict_proba(texts).tolist() == model.predict_proba(texts).tolist()

    loaded = b1_tfidf.load()
    assert loaded is not None and loaded.manifest["manifest_hash"] == manifest["manifest_hash"]
    config_path = b1_tfidf.MODEL_DIR / b1_tfidf.FILES["config"]
    config_path.write_text(config_path.read_text(encoding="utf-8").replace('"threshold"', '"threshold" ', 1), encoding="utf-8")
    b1_tfidf._cache["key"] = None
    with pytest.raises(b1_tfidf.ModelIntegrityError):
        b1_tfidf.load()


def test_training_and_validation_sets_never_return_test_documents(real_document):
    doc_id = real_document["id"]
    spans = [p["span_id"] for p in client.get(f"/api/documents/{doc_id}/passages").json()[:2]]
    for span in spans:
        client.put(f"/api/passages/{span}/label", json={"label": "requirement"})
    store.set_partition(doc_id, "test")
    assert training_set() == [] and validation_set() == []
    store.set_partition(doc_id, "train")
    assert {p.span_id for p in training_set()} == set(spans) and validation_set() == []
    store.set_partition(doc_id, "validation")
    assert training_set() == [] and {p.span_id for p in validation_set()} == set(spans)


# --- shared schema ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["The pump delivers 5 L/min at 20 °C.", "The relay shall open within 50 ms, and the indicator shall illuminate within 2 s."]
)
def test_detector_records_use_the_shared_schema(text):
    result = analyze_text(text)
    passage = {**result["passages"][0], "document_id": "doc_x"}
    decision = PassageDecision(passage["span_id"], True, "mandatory", "test", 0.9, "model")
    stored = [r["record"] for r in result["records"] if r["record"]["span_id"] == passage["span_id"]]
    for originals in ([], stored):
        records = detector_records("B1-test", "b1", passage, decision, result["source"], "0" * 64, originals)
        assert records
        for item in records:
            Requirement.model_validate(item["record"])
            assert span_aligned(item["record"], result["source"])
            assert item["record"]["trace"][0].startswith("detector:B1-test")


# --- evaluation module and command line ---------------------------------------------------------


def label_and_split(doc_id, partition):
    passages = client.get(f"/api/documents/{doc_id}/passages").json()
    for p in passages:
        client.put(f"/api/passages/{p['span_id']}/label", json={"label": "requirement" if p["detected"] else "non_requirement"})
    store.set_partition(doc_id, partition)  # stands in for a split manifest
    return passages


def test_b1_in_evaluation_uses_identical_passages_and_blocks_leakage(real_document, small_minimums):
    doc_id = real_document["id"]
    passages = label_and_split(doc_id, "test")
    learned = client.get("/api/evaluation").json()["learned"]
    assert learned["status"] == "none_trained" and learned["methods"]["b1"]["status"] == "not_trained"

    model, run_config, snapshot = b1_tfidf.train(*fixture_split())
    b1_tfidf.save(model, run_config, snapshot)
    result = client.get("/api/evaluation").json()["learned"]
    test = result["partitions"]["test"]
    assert result["status"] == "ok" and test["status"] == "ok" and result["warnings"] == []
    assert test["methods"] == ["b1"] and test["prediction_sources"] == {"b1": {"model": len(passages)}}
    assert test["metrics"]["b0"]["detection"]["labeled"] == test["metrics"]["b1"]["detection"]["labeled"] == len(passages)
    assert set(test["metrics"]["b1"]) == set(test["metrics"]["b0"])  # same metric structure for every method
    assert test["calibration"]["b1"]["n"] == len(passages)

    # A model fitted or tuned on a document that is now in test must not be scored on it.
    for key in ("training", "selection"):
        leaked = {**run_config, key: {**run_config[key], "documents": run_config[key]["documents"] + [doc_id]}}
        b1_tfidf.save(model, leaked, snapshot)
        result = client.get("/api/evaluation").json()["learned"]
        assert result["excluded"]["b1"]["test_document_in_training"] == len(passages)
        assert result["partitions"]["test"]["status"] == "no_predictions" and result["warnings"]


def test_training_documents_are_never_scored(real_document, small_minimums):
    doc_id = real_document["id"]
    label_and_split(doc_id, "train")
    model, run_config, snapshot = b1_tfidf.train(*fixture_split())
    b1_tfidf.save(
        model, {**run_config, "training": {**run_config["training"], "documents": run_config["training"]["documents"] + [doc_id]}}, snapshot
    )
    result = client.get("/api/evaluation").json()["learned"]
    assert result["excluded"]["b1"]["training_document"] == len(store.list_passages(doc_id))
    assert result["partitions"]["train"]["status"] == "no_predictions"


def test_too_few_labels_reports_no_metrics(real_document, small_minimums, monkeypatch):
    label_and_split(real_document["id"], "test")
    model, run_config, snapshot = b1_tfidf.train(*fixture_split())
    b1_tfidf.save(model, run_config, snapshot)
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 10_000)  # more labels than the sample has
    test = client.get("/api/evaluation").json()["learned"]["partitions"]["test"]
    assert test["status"] == "too_few_labels" and "Too few real gold labels" in test["reason"]
    assert "metrics" not in test and "calibration" not in test  # counts only, no metric values


def test_command_line_stops_without_enough_labels(capsys):
    assert b1_cli.main(["train"]) == 1
    assert "Too few real gold labels" in capsys.readouterr().err
    assert b1_cli.main(["evaluate"]) == 1
    assert "has not been trained" in capsys.readouterr().out
