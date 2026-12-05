"""Deployment behaviour: health check, storage mode, rate limits, metadata-only logs and input sanitization."""

import logging

import pytest
from fastapi.testclient import TestClient

from engireq import config, logs
from engireq.api import app
from engireq.guard import LIMITER, clean_text
from engireq.sample import build_sample_pdf

client = TestClient(app)


def test_health_reports_status_version_and_storage():
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["version"] and body["storage"] in ("persistent", "ephemeral")


def test_storage_mode_follows_the_environment(monkeypatch):
    monkeypatch.delenv("ENGIREQ_STORAGE", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    assert config.storage_mode() == "persistent"
    monkeypatch.setenv("RENDER", "true")  # Render sets this; its free plan has no persistent disk
    assert config.storage_mode() == "ephemeral"
    monkeypatch.setenv("ENGIREQ_STORAGE", "persistent")  # for a paid plan with a disk
    assert config.storage_mode() == "persistent"


def test_upload_rate_limit(monkeypatch):
    monkeypatch.setattr(config, "UPLOADS_PER_MINUTE", 2)
    LIMITER.reset()
    try:
        codes = [client.post("/api/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code for _ in range(3)]
        assert codes[:2] == [415, 415]
        third = client.post("/api/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
        assert third.status_code == 429 and int(third.headers["Retry-After"]) >= 1 and "Please wait" in third.json()["detail"]
        assert client.get("/api/health").status_code == 200  # the health check is never limited
    finally:
        LIMITER.reset()


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(logs.JsonFormatter().format(record))


@pytest.fixture
def captured():
    handler = Capture()
    logs.LOGGER.addHandler(handler)
    yield handler.lines
    logs.LOGGER.removeHandler(handler)


def test_logs_never_contain_document_text_names_or_secrets(captured, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret-value")
    content = build_sample_pdf()
    document = client.post("/api/documents", files={"file": ("Confidential Spec.pdf", content, "application/pdf")}).json()["document"]
    try:
        records = client.get(f"/api/documents/{document['id']}/records").json()
        record = records[0]
        client.post(f"/api/records/{record['id']}/decision", json={"decision": "accepted", "reviewer": "Jane Doe"})
        client.get(f"/api/documents/{document['id']}/export?format=csv&scope=all")
        client.post("/api/playground", json={"text": "The secret pump shall deliver 7 L/min."})
        text = "\n".join(captured)
        assert '"event": "upload_accepted"' in text and '"event": "review_action"' in text and '"event": "request"' in text
        for forbidden in (
            record["record"]["evidence"]["quoted_text"][:30],
            "Confidential Spec",
            "Jane Doe",
            "secret pump",
            "sk-test-secret-value",
            "testclient",
        ):
            assert forbidden not in text
    finally:
        client.delete(f"/api/documents/{document['id']}")


def test_log_fields_drop_content_and_secret_names():
    kept = logs.safe_fields({"document_id": "doc_1", "quoted_text": "x", "api_key": "y", "client_ip": "1.2.3.4", "note": "a\nb  c" * 50})
    assert set(kept) == {"document_id", "note"} and "\n" not in kept["note"] and len(kept["note"]) <= 120


def test_names_and_notes_are_sanitized():
    assert clean_text("  Ali\x00ce‮  Smith\n") == "Ali ce Smith"
    assert clean_text("x" * 500) == "x" * 80 and clean_text("   ") is None
