"""Two-annotator gold, agreement and source-safe splitting. Expected values are derived by hand in the comments."""

import json
import os
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf as fitz  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from engireq import splitting, store  # noqa: E402
from engireq.annotation import final_gold, final_label  # noqa: E402
from engireq.api import app  # noqa: E402
from engireq.metrics import cohen_kappa, kappa_counts, span_agreement, span_agreement_counts  # noqa: E402
from engireq.sample import build_sample_pdf  # noqa: E402

client = TestClient(app)
R, N, U = "requirement", "non_requirement", "uncertain"


def approx(value):
    return pytest.approx(float(value), abs=1e-12)


# --- final gold rules ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "labels, expected",
    [
        ({"A": R}, (R, "single:A")),
        ({"B": N}, (N, "single:B")),
        ({"A": R, "B": R}, (R, "agreed")),
        ({"A": R, "B": N}, (None, "disputed")),  # never resolved automatically
        ({"A": R, "B": N, "adjudicated": N}, (N, "adjudicated")),
        ({"A": R, "adjudicated": U}, (U, "adjudicated")),
        ({}, (None, "none")),
    ],
)
def test_final_label(labels, expected):
    assert final_label(labels) == expected


def gold_row(role, start, end, constraints=(), **fields):
    return {"role": role, "block_id": "b1", "start_char": start, "end_char": end, "constraints": list(constraints), **fields}


def c(operator, value, unit, condition=None, parameter=None):
    return {"parameter": parameter, "operator": operator, "value": value, "unit": unit, "condition": condition}


def test_final_gold_needs_exact_agreement_or_adjudication():
    a = gold_row("A", 0, 20, [c("<=", 60, "degC")], component="case")
    same = gold_row("B", 0, 20, [c("<=", 60.0, "degC")], component="Case")  # same after normalization
    other = gold_row("B", 0, 20, [c(">=", 60, "degC")], component="case")  # reversed operator
    assert final_gold([a, same]) == ([a], "agreed")
    assert final_gold([a, other]) == (None, "disputed")
    adjudicated = gold_row("adjudicated", 0, 20, [c("<=", 60, "degC")])
    assert final_gold([a, other, adjudicated]) == ([adjudicated], "adjudicated")
    assert final_gold([a]) == ([a], "single:A")


# --- agreement metrics by hand ------------------------------------------------------------------


def test_cohen_kappa_by_hand():
    # 10 passages: RR x4, NN x3, UU x1, RN x1, NR x1. Observed agreement 8/10.
    # Marginals: A = R 5, N 4, U 1; B = R 5, N 4, U 1. Chance = (25 + 16 + 1) / 100 = 0.42.
    # Kappa = (0.8 - 0.42) / (1 - 0.42) = 0.38 / 0.58 = 19/29.
    counts = kappa_counts([(R, R)] * 4 + [(N, N)] * 3 + [(U, U), (R, N), (N, R)])
    assert cohen_kappa(counts) == approx(Fraction(19, 29))
    assert cohen_kappa(kappa_counts([(R, R)] * 3)) is None  # chance agreement 1: kappa undefined, not 1
    assert cohen_kappa(kappa_counts([])) is None
    # Complete disagreement with balanced marginals: observed 0, chance 0.5 -> kappa -1.
    assert cohen_kappa(kappa_counts([(R, N), (N, R)])) == approx(-1)


def test_span_agreement_by_hand():
    # A marks [0, 20) and [30, 50); B marks [0, 20) and [30, 35). IoU of the second pair is 5/20 = 0.25 < 0.5.
    # Matched 1; agreement = 2 x 1 / (2 + 2) = 0.5. The matched pair has the same constraint: 1 tp, 0 fp, 0 fn.
    a = [gold_row("A", 0, 20, [c("<=", 5, "V")], component="relay"), gold_row("A", 30, 50)]
    b = [gold_row("B", 0, 20, [c("<=", 5, "V")], component="relay"), gold_row("B", 30, 35)]
    counts = span_agreement_counts(a, b, 0.5)
    assert counts["matched"] == 1 and span_agreement(counts) == 0.5
    assert (counts["c_tp"], counts["c_fp"], counts["c_fn"]) == (1, 0, 0) and counts["component_same"] == 1


# --- two annotators through the API -------------------------------------------------------------


@pytest.fixture
def document():
    doc = client.post("/api/documents", files={"file": ("spec.pdf", build_sample_pdf(), "application/pdf")}).json()["document"]
    yield doc
    client.delete(f"/api/documents/{doc['id']}")


def put(span, label, role, reviewer="t"):
    return client.put(f"/api/passages/{span}/label", json={"label": label, "role": role, "reviewer": reviewer}).json()


def test_annotators_are_stored_separately_and_combined(document):
    span = client.get(f"/api/documents/{document['id']}/passages").json()[0]["span_id"]
    p = put(span, R, "A", "alice")
    assert p["gold_label"] == R and p["label_status"] == "single:A"
    p = put(span, N, "B", "bob")
    assert p["annotations"]["A"]["label"] == R and p["annotations"]["B"]["label"] == N  # B did not overwrite A
    assert p["gold_label"] is None and p["label_status"] == "disputed"
    p = put(span, N, "adjudicated", "carol")
    assert p["gold_label"] == N and p["label_status"] == "adjudicated" and p["annotations"]["adjudicated"]["annotator"] == "carol"
    p = put(span, None, "adjudicated")
    assert p["gold_label"] is None and "adjudicated" not in p["annotations"]


def test_gold_requirements_belong_to_one_annotator(document):
    passage = next(p for p in client.get(f"/api/documents/{document['id']}/passages").json() if p["detected"])
    put(passage["span_id"], R, "A")
    body = {"quote": passage["text"], "role": "B", "component": "x", "constraints": []}
    assert client.post(f"/api/passages/{passage['span_id']}/gold", json=body).status_code == 409  # B has not labeled it
    put(passage["span_id"], R, "B")
    created = client.post(f"/api/passages/{passage['span_id']}/gold", json={**body, "modality": "mandatory"})
    assert created.status_code == 201 and created.json()["role"] == "B" and created.json()["component"] == "x"
    moved = client.put(f"/api/gold/{created.json()['id']}", json={**body, "role": "A"})
    assert moved.status_code == 409  # a requirement stays with the annotator who made it


def test_agreement_report_from_stored_annotations(document):
    passages = client.get(f"/api/documents/{document['id']}/passages").json()
    pairs = [(R, R)] * 4 + [(N, N)] * 3 + [(U, U), (R, N), (N, R)]
    for p, (a, b) in zip(passages, pairs, strict=False):
        put(p["span_id"], a, "A")
        put(p["span_id"], b, "B")
    agreement = client.get("/api/evaluation").json()["agreement"]
    assert agreement["passages_double_labeled"] == 10
    assert agreement["kappa"]["value"] == approx(Fraction(19, 29))  # the same table as test_cohen_kappa_by_hand
    assert agreement["kappa"]["ci95"] is None  # one document: no document-level interval
    assert agreement["label_status"] == {"agreed": 8, "disputed": 2}


def test_split_cannot_be_set_by_hand(document):
    response = client.patch(f"/api/documents/{document['id']}", json={"partition": "test"})
    assert response.status_code == 409 and "split manifest" in response.json()["detail"]


def test_migration_moves_existing_labels_to_annotator_a(document):
    span = client.get(f"/api/documents/{document['id']}/passages").json()[0]["span_id"]
    with store.connection() as db:  # a database as it was before two-annotator gold existed
        db.execute("DELETE FROM passage_annotations WHERE span_id = ?", (span,))
        db.execute("UPDATE passages SET gold_label = 'requirement', labeled_by = 'old' WHERE span_id = ?", (span,))
        db.execute("PRAGMA user_version = 1")
    store.init()
    p = store.get_passage(span)
    assert p["annotations"]["A"]["label"] == R and p["annotations"]["A"]["annotator"] == "old" and p["gold_label"] == R


# --- splitting ----------------------------------------------------------------------------------

WORDS = (
    "valve pump relay sensor housing cable module heater battery panel fan seal bolt bracket filter switch "
    "display motor gear shaft frame cover port lamp"
).split()


def paragraph(seed, length=120):
    import random

    generator = random.Random(seed)
    return " ".join(generator.choice(WORDS) for _ in range(length))


def make_pdf(text, title=""):
    document = fitz.open()
    page = document.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=9)
    document.set_metadata({"title": title})
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def split_dir(tmp_path):
    yield tmp_path / "splits"


@pytest.fixture
def corpus():
    """Eight documents: doc0 and doc1 have the same text in different files; doc2 is a near-duplicate of doc3."""
    texts = [paragraph(0), paragraph(0), paragraph(2), None, paragraph(4), paragraph(5), paragraph(6), paragraph(7)]
    words = texts[2].split()
    words[60] = "zebra"  # one word changed: 5 of 116 five-word shingles differ
    texts[3] = " ".join(words)
    ids = []
    for i, text in enumerate(texts):
        response = client.post("/api/documents", files={"file": (f"doc{i}.pdf", make_pdf(text, f"title {i}"), "application/pdf")})
        ids.append(response.json()["document"]["id"])
    assert len(set(ids)) == 8  # different files, so none was merged at upload
    yield ids
    for doc_id in ids:
        client.delete(f"/api/documents/{doc_id}")


def test_minhash_estimates_jaccard():
    a = splitting.shingles(paragraph(1))
    assert splitting.estimated_jaccard(splitting.minhash(a), splitting.minhash(a)) == 1.0
    b = splitting.shingles(paragraph(99))
    assert splitting.estimated_jaccard(splitting.minhash(a), splitting.minhash(b)) < 0.2


def test_assignment_is_seeded_and_close_to_70_15_15():
    groups = [[f"d{i:02d}"] for i in range(20)]
    first = splitting.assign(groups, {}, seed=7)
    assert first == splitting.assign(groups, {}, seed=7)
    counts = {s: sum(1 for v in first.values() if v == s) for s in splitting.SPLITS}
    assert counts == {"train": 14, "validation": 3, "test": 3}  # 0.70, 0.15, 0.15 of 20
    assert first != splitting.assign(groups, {}, seed=8)


def test_duplicate_groups_stay_together_and_fixed_assignments_never_move():
    groups = [["a", "b", "c"]] + [[f"d{i}"] for i in range(9)]
    result = splitting.assign(groups, {}, seed=1)
    assert len({result["a"], result["b"], result["c"]}) == 1
    fixed = {"d0": "test", "d1": "train"}
    again = splitting.assign([["d0", "new"], ["d1"]], fixed, seed=1)
    assert again == {"d0": "test", "new": "test", "d1": "train"}  # a new duplicate of a test document goes to test
    with pytest.raises(splitting.SplitRefused, match="different partitions"):
        splitting.assign([["d0", "d1"]], fixed)


def test_split_needs_a_licence_note_for_every_document(corpus, split_dir):
    with pytest.raises(splitting.SplitRefused, match="licence note"):
        splitting.plan(corpus, {corpus[0]: "public domain"}, directory=split_dir)


def test_split_refuses_synthetic_documents(split_dir):
    synthetic = client.post("/api/documents/sample").json()["document"]
    try:
        with pytest.raises(splitting.SplitRefused, match="Synthetic"):
            splitting.plan([synthetic["id"]], {synthetic["id"]: "ours"}, directory=split_dir)
    finally:
        client.delete(f"/api/documents/{synthetic['id']}")


def test_split_detects_duplicates_and_writes_an_immutable_manifest(corpus, split_dir):
    notes = {doc_id: "test fixture, generated" for doc_id in corpus}
    manifest = splitting.create(corpus, notes, directory=split_dir)
    reasons = {(p["a"], p["b"]): " ".join(p["reasons"]) for p in manifest["duplicate_pairs"]}
    same_text = tuple(sorted(corpus[:2]))
    near = tuple(sorted(corpus[2:4]))
    assert "same normalized text" in reasons[same_text] and "near-duplicate" in reasons[near]
    assert len(reasons) == 2  # nothing else is linked
    split_of = {d["id"]: d["split"] for d in manifest["documents"]}
    assert split_of[corpus[0]] == split_of[corpus[1]] and split_of[corpus[2]] == split_of[corpus[3]]
    assert {store.get_document(d)["partition"] for d in corpus} <= set(splitting.SPLITS)
    assert all(store.get_document(d)["partition"] == split_of[d] for d in corpus)  # applied to the documents
    assert all(d["licence_note"] == "test fixture, generated" for d in manifest["documents"])

    path = next(split_dir.glob("split-*.json"))
    assert not os.access(path, os.W_OK)  # read-only on disk
    with pytest.raises(FileExistsError):
        open(path, "x")
    os.chmod(path, 0o644)
    edited = json.loads(path.read_text())
    edited["documents"][0]["split"] = "train" if edited["documents"][0]["split"] != "train" else "test"
    path.write_text(json.dumps(edited))
    with pytest.raises(splitting.SplitRefused, match="never be edited"):
        splitting.current(split_dir)


def test_later_manifest_only_adds_documents(corpus, split_dir):
    notes = {doc_id: "test fixture, generated" for doc_id in corpus}
    first = splitting.create(corpus[:6], notes, directory=split_dir)
    second = splitting.create(corpus, notes, directory=split_dir)
    before = {d["id"]: d["split"] for d in first["documents"]}
    after = {d["id"]: d["split"] for d in second["documents"]}
    assert second["version"] == 2 and second["previous_manifest"] == first["manifest_hash"]
    assert all(after[d] == split for d, split in before.items())  # nothing assigned before ever moves
    assert len(list(split_dir.glob("split-*.json"))) == 2
    shutil.rmtree(split_dir)
