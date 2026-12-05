"""Demo mode: the synthetic demo workspace works end to end, is labelled everywhere, and never touches real data."""

import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engireq import config, splitting, store
from engireq.api import app
from engireq.methods import b1_tfidf
from engireq.methods.dataset import LabeledPassage, check_training_data

client = TestClient(app)
BACKEND = Path(__file__).resolve().parents[1]


def test_demo_mode_refuses_the_real_data_folder(monkeypatch):
    monkeypatch.setattr(config, "DEMO", True)
    with pytest.raises(RuntimeError, match="real data folder"):
        config.check_demo_data_dir(store.DEFAULT_DATA_DIR, store.DEFAULT_DATA_DIR)
    config.check_demo_data_dir(BACKEND / "demo-data", store.DEFAULT_DATA_DIR)  # its own folder is fine
    monkeypatch.setattr(config, "DEMO", False)
    config.check_demo_data_dir(store.DEFAULT_DATA_DIR, store.DEFAULT_DATA_DIR)  # normal mode on real data is fine


def test_synthetic_data_is_refused_outside_demo_mode(monkeypatch):
    monkeypatch.setattr(config, "DEMO", False)
    rows = [LabeledPassage(f"s{i}", f"d{i % 2}", "train", True, "The valve shall close.", i % 2 == 0) for i in range(4)]
    with pytest.raises(ValueError, match="real gold labels only"):
        check_training_data(rows, [])


@pytest.fixture
def demo_module(monkeypatch):
    """Import the generator without letting it change this test process's environment for other tests."""
    saved = {k: os.environ.get(k) for k in ("ENGIREQ_DATA_DIR", "ENGIREQ_DEMO")}
    sys.path.insert(0, str(BACKEND / "demo"))
    module = importlib.import_module("build_demo")
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    monkeypatch.setattr(config, "DEMO", True)
    yield module
    for document in client.get("/api/documents").json():
        client.delete(f"/api/documents/{document['id']}")
    shutil.rmtree(splitting.SPLIT_DIR, ignore_errors=True)
    shutil.rmtree(b1_tfidf.MODEL_DIR, ignore_errors=True)
    b1_tfidf._cache["key"] = None


def test_demo_builds_end_to_end_and_is_labelled(demo_module):
    for document in client.get("/api/documents").json():  # the demo is built into an empty workspace
        client.delete(f"/api/documents/{document['id']}")
    stats = demo_module.build(documents=6, seed=7, log=lambda _: None)
    assert stats["documents"] == 7 and stats["unmatched_sentences"] == 0  # 6 specifications + 1 near-duplicate
    assert stats["labeled_A"] > 200 and stats["gold_A"] > 100 and stats["labeled_B"] > 0
    assert stats["duplicate_pairs"] >= 1  # the near-duplicate was detected and kept with its original

    documents = client.get("/api/documents").json()
    assert all(d["synthetic"] for d in documents)
    assert {d["partition"] for d in documents} <= {"train", "validation", "test"}
    manifest = splitting.current()
    assert manifest["demo"] is True and all(d["licence_note"] == demo_module.LICENCE_NOTE for d in manifest["documents"])
    model = b1_tfidf.load()
    assert model is not None and model.config["demo"] is True

    assert client.get("/api/health").json()["demo"] is True
    evaluation = client.get("/api/evaluation").json()
    assert evaluation["demo"] is True and evaluation["agreement"]["status"] == "ok"
    assert evaluation["learned"]["partitions"]["test"]["status"] == "ok"  # real metric computation on the demo split

    record = client.get(f"/api/documents/{documents[0]['id']}/records").json()[0]
    assert record["review_status"] == "unreviewed"  # reviews are never pre-filled
    client.post(f"/api/records/{record['id']}/decision", json={"decision": "accepted", "reviewer": "presenter"})
    line = client.get(f"/api/documents/{documents[0]['id']}/export?format=jsonl&scope=all&include_failed=true").text.splitlines()[0]
    assert json.loads(line)["data_origin"].startswith("DEMO")
