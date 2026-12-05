"""B3 / B4 tests with a fake provider. No network call is ever made: ``llm.post`` is replaced in every test."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf as fitz  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engireq import config, llm, store  # noqa: E402
from engireq.api import app  # noqa: E402
from engireq.methods import b1_tfidf  # noqa: E402
from engireq.methods.dataset import LabeledPassage  # noqa: E402
from engireq.sample import build_sample_pdf  # noqa: E402
from engireq.validate import FULL, OFF, ValidatorConfig, validate_record  # noqa: E402

client = TestClient(app)
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "regression.json"
TARGET_LINES = [
    "The relay shall open within 50 ms.",
    "The housing is painted grey.",
    "The pump shall deliver at least 5 L/min.",
    "Operators may restart the unit manually.",
]


def make_pdf(lines):
    document = fitz.open()
    page = document.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 72 + 40 * i), line, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


def honest_answer(text):
    """What a well-behaved model would return for the target sentences."""
    if "shall" not in text:
        return {"is_requirement": False, "modality": "informational", "reason": "no modal", "records": []}
    constraints = []
    for words, op, value, unit in (("within 50 ms", "<=", 50, "ms"), ("at least 5 L/min", ">=", 5, "L/min")):
        if words in text:
            start = text.index(words)
            constraints.append(
                {
                    "parameter": None,
                    "operator": op,
                    "value": value,
                    "tolerance": None,
                    "unit": unit,
                    "condition": None,
                    "surface_text": words,
                    "surface_start": start,
                    "surface_end": start + len(words),
                }
            )
    return {
        "is_requirement": True,
        "modality": "mandatory",
        "reason": "shall",
        "records": [
            {
                "quote": text.rstrip("."),
                "quote_start": 0,
                "quote_end": len(text.rstrip(".")),
                "component": None,
                "action_or_state": None,
                "negated": False,
                "condition": None,
                "exception": None,
                "requirement_type": "performance",
                "constraints": constraints,
            }
        ],
    }


class FakeProvider:
    """Stands in for OpenRouter. Records each request body; answers from the passage in the last user message."""

    def __init__(self, answer=honest_answer, raw=None):
        self.bodies = []
        self.answer = answer
        self.raw = raw

    def __call__(self, body):
        self.bodies.append(body)
        passage = json.loads(body["messages"][-1]["content"])["passage"]
        content = self.raw if self.raw is not None else json.dumps(self.answer(passage))
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0001}}


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    fake = FakeProvider()
    monkeypatch.setattr(llm, "post", fake)
    return fake


@pytest.fixture
def documents():
    """A train document with reviewer-approved records (few-shot source) and a test document to extract from."""
    dev = client.post("/api/documents", files={"file": ("dev.pdf", build_sample_pdf(), "application/pdf")}).json()["document"]
    target = client.post("/api/documents", files={"file": ("target.pdf", make_pdf(TARGET_LINES), "application/pdf")}).json()["document"]
    for record in client.get(f"/api/documents/{dev['id']}/records").json():
        client.post(f"/api/records/{record['id']}/decision", json={"decision": "accepted", "reviewer": "t"})
    for p in client.get(f"/api/documents/{dev['id']}/passages").json():
        client.put(f"/api/passages/{p['span_id']}/label", json={"label": "requirement" if p["detected"] else "non_requirement"})
    for p in client.get(f"/api/documents/{target['id']}/passages").json():
        client.put(f"/api/passages/{p['span_id']}/label", json={"label": "requirement" if "shall" in p["text"] else "non_requirement"})
    client.patch(f"/api/documents/{dev['id']}", json={"external_ok": True})
    client.patch(f"/api/documents/{target['id']}", json={"external_ok": True})
    store.set_partition(dev["id"], "train")  # stands in for a split manifest
    store.set_partition(target["id"], "test")
    yield store.get_document(dev["id"]), store.get_document(target["id"])
    for doc in (dev, target):
        client.delete(f"/api/documents/{doc['id']}")
    shutil.rmtree(b1_tfidf.MODEL_DIR, ignore_errors=True)
    b1_tfidf._cache["key"] = None


# --- schema, request and parsing ----------------------------------------------------------------


def test_output_schema_is_strict():
    def walk(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for child in node["properties"].values():
                walk(child)
        if "items" in node:
            walk(node["items"])

    walk(llm.output_schema())


def test_request_body_constrained_and_free(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    messages = llm.build_messages("The relay shall open.", None, [])
    constrained = llm.request_body(messages, constrained=True)
    assert constrained["response_format"]["type"] == "json_schema" and constrained["response_format"]["json_schema"]["strict"] is True
    assert constrained["provider"] == {"require_parameters": True}
    assert constrained["temperature"] == 0 and constrained["seed"] == llm.DECODING["seed"]
    free = llm.request_body(messages, constrained=False)
    assert "response_format" not in free and "provider" not in free and free["temperature"] == 0
    assert "test-key-not-real" not in json.dumps(constrained) + json.dumps(free)  # the key only goes in the header


def test_parse_answer_strips_only_a_code_fence():
    assert llm.parse_answer('```json\n{"is_requirement": false}\n```')[0] == {"is_requirement": False}
    assert llm.parse_answer("The passage is a requirement.")[0] is None
    assert llm.parse_answer("[1, 2]")[0] is None


# --- records are never repaired -----------------------------------------------------------------

BLOCK = "Intro. The relay shall open within 50 ms."
PASSAGE = {
    "span_id": "d:p01:b001:0002",
    "document_id": "d",
    "block_id": "b001",
    "page": 1,
    "section": None,
    "rects": [],
    "start_char": 7,
    "end_char": len(BLOCK),
    "text": BLOCK[7:],
}


def build(record_overrides=None, **answer_overrides):
    answer = honest_answer(PASSAGE["text"])
    answer["records"][0].update(record_overrides or {})
    answer.update(answer_overrides)
    return llm.build_records(PASSAGE, BLOCK, answer, "d", "0" * 64, "B3-test", [])[0]


def test_offsets_are_kept_as_stated_not_repaired():
    record = build({"quote_start": 1, "quote_end": 34})  # the right words, stated one character too late
    assert record["evidence"]["start_char"] == 8 and record["evidence"]["quoted_text"] == "The relay shall open within 50 ms"
    assert any("not at the stated offsets" in t for t in record["trace"])
    assert validate_record(record, BLOCK, FULL)["overall"] == "abstain"
    assert validate_record(record, BLOCK, ValidatorConfig(span=False))["overall"] != "abstain"
    assert validate_record(record, BLOCK, OFF)["overall"] == "pass"


def test_correct_offsets_pass_and_null_slots_stay_null():
    record = build()
    assert record["evidence"]["start_char"] == 7 and record["component"] is None and record["condition"] is None
    assert validate_record(record, BLOCK, FULL)["source_alignment_status"] == "verified"


def test_invalid_values_are_kept_and_flagged():
    record = build({"requirement_type": "Performance"})
    assert record["requirement_type"] == "Performance"  # not changed to an allowed value
    assert validate_record(record, BLOCK)["overall"] == "abstain"
    answer = honest_answer(PASSAGE["text"])
    answer["records"][0]["constraints"][0]["unit"] = "milliseconds"
    record = llm.build_records(PASSAGE, BLOCK, answer, "d", "0" * 64, "B3-test", [])[0]
    assert record["constraints"][0]["unit"] == "milliseconds"  # not mapped to "ms"
    assert validate_record(record, BLOCK)["overall"] == "abstain"


def test_missing_offsets_are_flagged():
    record = build({"quote_start": None, "quote_end": None})
    assert "span_not_stated" in record["quality_flags"]
    assert (record["evidence"]["start_char"], record["evidence"]["end_char"]) == (PASSAGE["start_char"], PASSAGE["end_char"])
    assert validate_record(record, BLOCK)["overall"] == "abstain"  # the quote is not the whole passage


def test_validator_switches_are_independent():
    record = build()
    record["constraints"][0]["operator"] = ">="  # reversed: "within 50 ms" is an upper limit
    assert validate_record(record, BLOCK)["overall"] == "abstain"
    assert validate_record(record, BLOCK, ValidatorConfig(polarity=False))["overall"] != "abstain"
    assert validate_record(record, BLOCK, ValidatorConfig(span=False))["overall"] == "abstain"


# --- data protection and few-shot examples ------------------------------------------------------


def test_restricted_document_is_never_sent(provider, documents):
    _, target = documents
    client.patch(f"/api/documents/{target['id']}", json={"external_ok": False})
    response = client.post(f"/api/documents/{target['id']}/ai", json={"gate": "none"})
    assert response.status_code == 403 and "not marked for external use" in response.json()["detail"]
    assert provider.bodies == []


def test_fewshot_examples_come_only_from_shareable_train_documents(documents):
    dev, _ = documents
    examples = llm.select_examples()
    assert len(examples) == llm.FEWSHOT_POSITIVE + llm.FEWSHOT_NEGATIVE
    assert {e["passage"]["document_id"] for e in examples} == {dev["id"]}
    assert [e["passage"]["span_id"] for e in examples] == [e["passage"]["span_id"] for e in llm.select_examples()]  # fixed seed
    for e in examples:
        for r in e["answer"]["records"]:
            assert e["passage"]["text"][r["quote_start"] : r["quote_end"]] == r["quote"]
    client.patch(f"/api/documents/{dev['id']}", json={"external_ok": False})
    with pytest.raises(llm.ExtractionRefused, match="few-shot|reviewer-approved"):
        llm.select_examples()
    client.patch(f"/api/documents/{dev['id']}", json={"external_ok": True})
    store.set_partition(dev["id"], "test")
    with pytest.raises(llm.ExtractionRefused):
        llm.select_examples()


# --- runs, logging and evaluation ---------------------------------------------------------------


def test_b3_run_logs_every_call(provider, documents):
    _, target = documents
    llm.start_run(target, None, None, llm.RunConfig(gate="none"), background=False)
    run = store.latest_run(target["id"])
    calls = store.run_calls(run["id"])
    passages = store.list_passages(target["id"])
    assert run["status"] == "done" and len(calls) == len(passages) == len(provider.bodies)
    for call in calls:
        settings = json.loads(call["settings"])
        assert call["model"] == llm.model_name() and call["prompt_version"] == llm.PROMPT_VERSION and call["status"] == "ok"
        assert settings["decoding"] == llm.DECODING and settings["config"]["gate"] == "none" and len(settings["fewshot_spans"]) == 4
        assert call["prompt_tokens"] == 100 and call["completion_tokens"] == 20 and call["elapsed_ms"] >= 0 and call["response"]
        assert "test-key-not-real" not in json.dumps(call)
    assert store.list_records(target["id"], "ai") == []  # an ablation run never replaces the records under review


def fixture_split():
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rows = [
        LabeledPassage(f"f:{i:03d}", f"doc_f{i % 5}", "validation" if i % 5 == 4 else "train", False, c["text"], c["is_requirement"])
        for i, c in enumerate(cases)
    ]
    return [p for p in rows if p.partition == "train"], [p for p in rows if p.partition == "validation"]


@pytest.fixture
def small_minimums(monkeypatch):
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 1)  # tiny fixtures; these tests check wiring, not results
    monkeypatch.setattr(config, "B1_MIN_VALIDATION_LABELS_PER_CLASS", 1)


def test_b4_sends_only_detector_positive_passages(provider, documents, small_minimums):
    _, target = documents
    b1_tfidf.save(*b1_tfidf.train(*fixture_split()))
    llm.start_run(target, None, None, llm.REVIEW_CONFIG, background=False)
    run = store.latest_run(target["id"])
    sent = {c["span_id"] for c in store.run_calls(run["id"])}
    model = b1_tfidf.load()
    decisions, _ = model.decide(store.list_passages(target["id"]), {target["id"]: "test"})
    assert sent == {s for s, d in decisions.items() if d.is_requirement}
    assert json.loads(run["config"])["gate"]["gate"] == "b1"
    statuses = {p["span_id"]: p["ai"]["status"] for p in store.list_passages(target["id"])}
    assert all(statuses[s] == "decided" for s in sent) and all(v == "gated_out" for s, v in statuses.items() if s not in sent)


def test_variants_and_ablations_are_compared_on_identical_passages(provider, documents, small_minimums):
    _, target = documents
    b1_tfidf.save(*b1_tfidf.train(*fixture_split()))

    def shifted(text):  # every quote stated one character late: B4 holds these back, B4 without span check does not
        answer = honest_answer(text)
        for r in answer["records"]:
            r["quote_start"] += 1
            r["quote_end"] += 1
        return answer

    llm.start_run(target, None, None, llm.RunConfig(gate="none"), background=False)  # B3, constrained
    provider.raw = "Sure! Here is the JSON you asked for."
    llm.start_run(target, None, None, llm.RunConfig(constrained=False, gate="none"), background=False)  # B3, free text
    provider.raw, provider.answer = None, shifted
    llm.start_run(target, None, None, llm.REVIEW_CONFIG, background=False)  # B4 (and its validator ablations)

    result = client.get("/api/evaluation").json()["llm"]
    test = result["partitions"]["test"]
    assert result["status"] == "ok" and test["status"] == "ok"
    assert set(test["variants"]) == {"b3", "b3-free", "b4", "b4-noval", "b4-nospan"}
    labeled = len(store.list_passages(target["id"]))
    for key in test["variants"] + ["b0"]:
        assert test["metrics"][key]["detection"]["labeled"] == labeled  # identical passages for every variant
    facts = test["facts"]
    assert facts["b3-free"]["invalid_outputs"] == facts["b3-free"]["calls"] and test["metrics"]["b3-free"]["detection"]["confusion"]["tp"] == 0
    assert facts["b4"]["records"] > 0 and facts["b4"]["delivered"] == 0 and facts["b4"]["held_for_review_rate"] == 1.0
    assert facts["b4-nospan"]["delivered"] == facts["b4"]["records"] and facts["b4-noval"]["delivered"] == facts["b4"]["records"]
    assert facts["b4"]["quotes_misplaced"] == facts["b4"]["records"] and facts["b4-noval"]["shares_calls_with"] == "b4"
    assert facts["b3"]["prompt_tokens"] == 100 * facts["b3"]["calls"] and facts["b3"]["models"] == [llm.model_name()]
