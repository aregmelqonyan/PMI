"""PDF ingestion: upload checks with readable messages, per-page reports, and background progress.

Every PDF here is generated in the test, so no external file is needed. Extraction itself is unchanged and is pinned
by tests/test_golden.py; these tests only check that problems are reported instead of failing silently.
"""

import hashlib
import io
import time

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from engireq import config
from engireq.api import app

client = TestClient(app)


def pdf(build) -> bytes:
    document = fitz.open()
    build(document)
    data = document.tobytes()
    document.close()
    return data


def two_columns(document):
    page = document.new_page(width=595, height=842)
    for column, x in enumerate((40, 320)):
        for row in range(3):
            y = 80 + row * 150
            page.insert_textbox(
                fitz.Rect(x, y, x + 235, y + 120),
                f"Column {column + 1}, paragraph {row + 1}. The pump shall deliver at least {row + 2} L/min "
                "during normal operation of the cooling loop.",
                fontsize=10,
            )


def table(document):
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), "Table 1 lists the electrical limits of the unit.", fontsize=11)
    cells = [["Parameter", "Limit", "Unit"], ["Voltage", "28", "V"], ["Current", "2", "A"], ["Power", "56", "W"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            rect = fitz.Rect(50 + c * 150, 100 + r * 30, 200 + c * 150, 130 + r * 30)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 5, rect.y0 + 20), text, fontsize=10)


def text_then_empty_page(document):
    page = document.new_page()
    page.insert_text((72, 72), "The housing shall be made of aluminium.", fontsize=11)
    document.new_page()  # no text layer at all, like an unprocessed scan


def footnote(document):
    page = document.new_page(width=595, height=842)
    for i in range(6):
        page.insert_text((72, 100 + i * 20), f"The relay number {i} shall open within 50 ms of the command.", fontsize=11)
    page.insert_text((72, 780), "1 Measured at the connector, see test procedure TP-12.", fontsize=7)


def upload(content: bytes, name: str = "test.pdf", **params):
    return client.post("/api/documents", params=params, files={"file": (name, content, "application/pdf")})


@pytest.fixture
def cleanup():
    created = []
    yield created
    for doc_id in created:
        client.delete(f"/api/documents/{doc_id}")


def ingest(content: bytes, cleanup) -> dict:
    response = upload(content)
    assert response.status_code == 201, response.text
    document = response.json()["document"]
    cleanup.append(document["id"])
    return document


# --- every upload records its hash and page count -----------------------------------------------


def test_sha256_and_page_count_are_recorded(cleanup):
    content = pdf(text_then_empty_page)
    document = ingest(content, cleanup)
    assert document["sha256"] == hashlib.sha256(content).hexdigest()
    assert document["page_count"] == 2 and len(document["pages"]) == 2


# --- per-page reports ---------------------------------------------------------------------------


def test_empty_page_is_reported_not_processed(cleanup):
    document = ingest(pdf(text_then_empty_page), cleanup)
    reports = {r["page"]: r for r in document["page_reports"]}
    assert reports[1]["status"] == "processed"
    assert reports[2]["status"] == "not_processed_scanned" and "OCR is not run" in reports[2]["warnings"][0]
    assert document["scanned_pages"] == [2]


def test_two_column_layout_is_reported(cleanup):
    document = ingest(pdf(two_columns), cleanup)
    assert any("Two-column" in w for w in document["page_reports"][0]["warnings"])


def test_table_is_reported(cleanup):
    document = ingest(pdf(table), cleanup)
    assert any("table" in w for w in document["page_reports"][0]["warnings"])


def test_footnote_is_reported(cleanup):
    document = ingest(pdf(footnote), cleanup)
    assert any("Footnote" in w for w in document["page_reports"][0]["warnings"])


def test_plain_page_has_no_layout_warnings(cleanup):
    document = ingest(pdf(lambda d: d.new_page().insert_text((72, 72), "The valve shall close within 2 s.", fontsize=11)), cleanup)
    assert document["page_reports"][0] == {"page": 1, "status": "processed", "characters": 33, "warnings": []}


# --- refused uploads, with messages for people --------------------------------------------------


def test_damaged_pdf_is_refused():
    response = upload(b"%PDF-1.7\n" + bytes(range(256)) * 4)
    assert response.status_code == 422
    assert response.json()["detail"] in ("This PDF is damaged and cannot be opened.", "This PDF has no pages.")


def test_truncated_pdf_is_refused_or_reported_as_repaired(cleanup):
    content = pdf(two_columns)
    response = upload(content[: len(content) // 3])
    if response.status_code == 201:  # PyMuPDF could repair it: the repair must be visible, never silent
        document = response.json()["document"]
        cleanup.append(document["id"])
        assert any("repaired" in w for w in document["warnings"])
    else:
        assert response.status_code == 422 and response.json()["detail"] in ("This PDF is damaged and cannot be opened.", "This PDF has no pages.")


def test_password_protected_pdf_is_refused():
    document = fitz.open()
    document.new_page().insert_text((72, 72), "Secret requirement text.", fontsize=11)
    buffer = io.BytesIO()
    document.save(buffer, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    response = upload(buffer.getvalue())
    assert response.status_code == 422 and "password protected" in response.json()["detail"]


def test_non_pdf_and_empty_files_are_refused():
    assert upload(b"PK\x03\x04 a zip file", "spec.pdf").status_code == 415
    assert "not a PDF" in upload(b"hello", "notes.txt").json()["detail"]
    assert upload(b"").json()["detail"] == "The file is empty."


def test_size_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    response = upload(pdf(text_then_empty_page))
    assert response.status_code == 413 and "limit is 0 MB" in response.json()["detail"]


def test_filename_is_sanitized(cleanup):
    from engireq.guard import clean_filename

    response = upload(pdf(table), "../../etc/<evil>name.pdf")
    document = response.json()["document"]
    cleanup.append(document["id"])
    assert document["filename"] == "_evil_name.pdf"
    assert clean_filename("a\x00b\u202ec.pdf") == "abc.pdf" and clean_filename("") == "document.pdf"


# --- background upload with progress ------------------------------------------------------------


def test_background_upload_reports_progress_and_finishes(cleanup):
    content = pdf(lambda d: [d.new_page().insert_text((72, 72), f"Page {i}: the seal shall withstand 2 bar.", fontsize=11) for i in range(5)])
    response = upload(content, background="true")
    assert response.status_code == 202
    job = response.json()["job"]
    assert job["pages_total"] == 5 and job["status"] in ("queued", "parsing", "extracting", "saving", "done")
    for _ in range(200):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert job["status"] == "done" and job["pages_done"] == 5 and job["document"]["page_count"] == 5
    cleanup.append(job["document"]["id"])
    assert client.get("/api/jobs/unknown").status_code == 404


def test_background_upload_refuses_bad_files_immediately():
    response = upload(b"%PDF-1.7\n" + bytes(200), background="true")
    assert response.status_code == 422  # checked before any job starts
