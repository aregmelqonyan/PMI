"""End-to-end flows: upload, extract, review (with undo), export, change log, and backup/restore.

Every record still needs a person's decision: these tests check that undo, exports and backups keep the full history
and never let a record whose evidence check failed into an export unmarked.
"""

import csv
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from engireq import __version__, store
from engireq.api import app
from engireq.sample import build_sample_pdf

client = TestClient(app)


@pytest.fixture
def document():
    doc = client.post("/api/documents", files={"file": ("spec.pdf", build_sample_pdf(), "application/pdf")}).json()["document"]
    yield doc
    client.delete(f"/api/documents/{doc['id']}")


def records(doc_id):
    return client.get(f"/api/documents/{doc_id}/records").json()


def target(doc_id):
    return next(r for r in records(doc_id) if "shall not exceed 60" in r["record"]["evidence"]["quoted_text"])


def decide(record_id, decision, reviewer="ann"):
    return client.post(f"/api/records/{record_id}/decision", json={"decision": decision, "reviewer": reviewer}).json()


def test_every_record_starts_unreviewed_and_keeps_its_original(document):
    rows = records(document["id"])
    assert rows and all(r["review_status"] == "unreviewed" for r in rows)  # nothing is accepted automatically
    assert all(r["original_record"] == r["record"] for r in rows)


def test_undo_restores_the_previous_state_and_keeps_history(document):
    item = target(document["id"])
    rid = item["id"]
    assert decide(rid, "accepted")["review_status"] == "accepted"
    undone = client.post(f"/api/records/{rid}/undo?reviewer=ann").json()
    assert undone["review_status"] == "unreviewed"
    history = client.get(f"/api/records/{rid}/history").json()
    assert [e["action"] for e in history] == ["undo", "accepted"]  # the decision stays in the log
    assert history[0]["status_before"] == "accepted" and history[0]["status_after"] == "unreviewed"
    assert client.post(f"/api/records/{rid}/undo").status_code == 409  # an undo is not undone again

    constraint = item["record"]["constraints"][0]
    edited = client.patch(f"/api/records/{rid}", json={"reviewer": "ann", "component": "battery case"}).json()
    assert edited["record"]["component"] == "battery case" and edited["original_record"]["component"] == item["record"]["component"]
    undone = client.post(f"/api/records/{rid}/undo").json()
    assert undone["record"] == item["record"] and undone["review_status"] == "unreviewed"
    assert undone["original_record"] == item["original_record"]  # the original output was never touched
    assert constraint == undone["record"]["constraints"][0]


def test_exports_include_review_fields_and_mark_failed_evidence(document):
    overridden = target(document["id"])
    verified = [r for r in records(document["id"]) if r["validation"]["source_alignment_status"] == "verified" and r["id"] != overridden["id"]]
    good, rejected = verified[0], verified[1]
    decide(good["id"], "accepted")
    decide(rejected["id"], "rejected", "bob")
    # A correction that contradicts the source fails the evidence check; accepting it anyway is an override.
    bad = {**overridden["record"]["constraints"][0], "operator": ">="}
    client.patch(f"/api/records/{overridden['id']}", json={"reviewer": "ann", "constraints": [bad]})
    assert decide(overridden["id"], "accepted")["validation"]["overall"] == "abstain"

    approved = client.get(f"/api/documents/{document['id']}/export?format=jsonl&scope=approved")
    lines = [json.loads(line) for line in approved.text.splitlines()]
    assert [r["requirement_id"] for r in lines] == [good["record"]["requirement_id"]]  # the failed one is left out
    assert approved.headers["X-EngiReq-Excluded-Failed"] == "1"
    row = lines[0]
    for field in ("document_id", "source_sha256", "evidence", "constraints", "review_status", "reviewer", "reviewed_at", "tool_version"):
        assert field in row
    assert row["tool_version"] == __version__ and row["evidence_check"] == "passed" and row["reviewer"] == "ann"

    with_failed = client.get(f"/api/documents/{document['id']}/export?format=csv&scope=approved&include_failed=true")
    table = list(csv.DictReader(io.StringIO(with_failed.text)))
    marked = [r for r in table if r["requirement_id"] == overridden["record"]["requirement_id"]]
    assert marked and all(r["evidence_check"].startswith("FAILED") for r in marked)
    assert {"page", "start_char", "end_char", "quoted_text", "reviewer", "reviewed_at", "tool_version", "source_sha256"} <= set(table[0])

    rejected_rows = client.get(f"/api/documents/{document['id']}/export?format=jsonl&scope=rejected").text.splitlines()
    assert [json.loads(r)["review_status"] for r in rejected_rows] == ["rejected"]
    corrected = client.get(f"/api/documents/{document['id']}/export?format=jsonl&scope=corrected&include_failed=true").text.splitlines()
    assert all(json.loads(r)["review_status"] == "corrected" for r in corrected)


def test_change_log_is_viewable_and_exportable(document):
    item = target(document["id"])
    client.patch(f"/api/records/{item['id']}", json={"reviewer": "ann", "component": "battery case"})
    decide(item["id"], "accepted")
    log = client.get(f"/api/documents/{document['id']}/audit").json()
    edit = next(e for e in log if e["action"] == "edit")
    assert edit["before"]["component"] == item["record"]["component"] and edit["after"]["component"] == "battery case"
    assert edit["actor"] == "ann" and edit["at"]
    exported = client.get(f"/api/audit/export?format=csv&document_id={document['id']}").text
    rows = list(csv.DictReader(io.StringIO(exported)))
    assert [r["action"] for r in rows] == ["edit", "accepted"] and json.loads(rows[0]["before"])["component"] == item["record"]["component"]
    assert all(r["tool_version"] == __version__ for r in rows)


def test_backup_and_restore_keep_every_review_and_the_change_log(document):
    item = target(document["id"])
    decide(item["id"], "accepted")
    client.put(f"/api/passages/{item['record']['span_id']}/label", json={"label": "requirement", "reviewer": "ann"})
    archive = client.get("/api/backup")
    assert archive.status_code == 200 and archive.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(archive.content)).namelist()
    assert "engireq.sqlite3" in names and "backup.json" in names and any(n.startswith("pdfs/") for n in names)

    refused = client.post("/api/restore", files={"file": ("b.zip", archive.content, "application/zip")})
    assert refused.status_code == 409 and "empty workspace" in refused.json()["detail"]  # never overwrites

    for doc in client.get("/api/documents").json():
        client.delete(f"/api/documents/{doc['id']}")
    restored = client.post("/api/restore", files={"file": ("b.zip", archive.content, "application/zip")})
    assert restored.status_code == 200, restored.text
    again = next(r for r in records(document["id"]) if r["id"] == item["id"])
    assert again["review_status"] == "accepted"
    assert [e["action"] for e in client.get(f"/api/records/{item['id']}/history").json()] == ["accepted"]
    assert store.get_passage(item["record"]["span_id"])["gold_label"] == "requirement"
    assert client.get(f"/api/documents/{document['id']}/pages/1.png").status_code == 200  # the PDF came back too


def test_restore_refuses_damaged_or_foreign_files(document):
    archive = client.get("/api/backup").content
    for doc in client.get("/api/documents").json():
        client.delete(f"/api/documents/{doc['id']}")
    assert client.post("/api/restore", files={"file": ("x.zip", b"not a zip", "application/zip")}).status_code == 409

    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive)) as source, zipfile.ZipFile(buffer, "w") as tampered:
        for name in source.namelist():
            data = source.read(name)
            tampered.writestr(name, data + b"x" if name.startswith("pdfs/") else data)
    response = client.post("/api/restore", files={"file": ("x.zip", buffer.getvalue(), "application/zip")})
    assert response.status_code == 409 and "checksum" in response.json()["detail"]

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as foreign:
        foreign.writestr("../evil.sh", "rm -rf /")
    assert client.post("/api/restore", files={"file": ("x.zip", buffer.getvalue(), "application/zip")}).status_code == 409
    assert client.get("/api/documents").json() == []  # nothing was written by a refused restore


def test_frontend_routes_serve_the_app():
    from engireq import api

    if not api._DIST.is_dir():
        pytest.skip("frontend is not built")
    for path in ("/", "/documents", "/playground", "/evaluation", "/documents/doc_x"):
        response = client.get(path)
        assert response.status_code == 200 and '<div id="root">' in response.text
    assert client.get("/api/does-not-exist").status_code == 404
