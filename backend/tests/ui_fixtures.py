"""Writes realistic API responses for the frontend smoke tests (frontend/src/__tests__/fixtures/).

Run from backend/:  .venv/bin/python -I tests/ui_fixtures.py
Uses a temporary data directory and the synthetic sample only, so no real document is ever copied into the tests.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-ui-fixtures-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from engireq.api import app  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "frontend" / "src" / "__tests__" / "fixtures"
client = TestClient(app)
document = client.post("/api/documents/sample").json()["document"]
doc_id = document["id"]
responses = {
    "health": client.get("/api/health").json(),
    "meta": client.get("/api/meta").json(),
    "documents": client.get("/api/documents").json(),
    "document": client.get(f"/api/documents/{doc_id}").json(),
    "records": client.get(f"/api/documents/{doc_id}/records").json(),
    "passages": client.get(f"/api/documents/{doc_id}/passages").json(),
    "ai_status": client.get(f"/api/documents/{doc_id}/ai").json(),
    "evaluation": client.get("/api/evaluation").json(),
    "split": client.get("/api/split").json(),
    "playground": client.post("/api/playground", json={"text": "The relay shall open within 50 ms."}).json(),
}
OUT.mkdir(parents=True, exist_ok=True)
for name, value in responses.items():
    (OUT / f"{name}.json").write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
print(f"wrote {len(responses)} fixtures to {OUT}")
