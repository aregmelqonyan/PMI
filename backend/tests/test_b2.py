"""B2 tests with a tiny, randomly initialized DistilBERT and a tokenizer built from the test fixture.

Nothing is downloaded: Hugging Face runs offline here, and the backbone is a local directory. These tests check the
training, selection, storage and evaluation code paths, never model quality.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # any attempt to reach the network fails instead of downloading
os.environ["TRANSFORMERS_OFFLINE"] = "1"
if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fastapi.testclient import TestClient  # noqa: E402
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers  # noqa: E402

from engireq import config, store  # noqa: E402
from engireq.api import app  # noqa: E402
from engireq.methods import b2_distilbert, b2_train  # noqa: E402
from engireq.methods.base import ModelIntegrityError  # noqa: E402
from engireq.methods.dataset import LabeledPassage, context_windows  # noqa: E402
from engireq.sample import build_sample_pdf  # noqa: E402

client = TestClient(app)
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "regression.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))  # 27 requirement, 11 not


def fixture_split(validation_documents=1):
    """Fixture sentences over 5 fake documents: the last ``validation_documents`` are validation, the rest train."""
    rows = [
        LabeledPassage(
            f"fake{i % 5}:p01:b001:{i:04d}",
            f"doc_fake{i % 5}",
            "validation" if i % 5 >= 5 - validation_documents else "train",
            False,
            c["text"],
            c["is_requirement"],
        )
        for i, c in enumerate(CASES)
    ]
    return [p for p in rows if p.partition == "train"], [p for p in rows if p.partition == "validation"]


@pytest.fixture(autouse=True)
def small_minimums(monkeypatch):
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 2)  # the fixture is small; these tests check code paths
    monkeypatch.setattr(config, "B1_MIN_VALIDATION_LABELS_PER_CLASS", 1)


@pytest.fixture(scope="module")
def tiny_backbone(tmp_path_factory):
    """A one-layer DistilBERT with random weights and a WordPiece vocabulary learned from the fixture sentences."""
    directory = tmp_path_factory.mktemp("tiny-distilbert")
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tokenizer.train_from_iterator([c["text"] for c in CASES] * 2, trainers.WordPieceTrainer(vocab_size=400, special_tokens=specials))
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)]
    )
    fast = transformers.DistilBertTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]"
    )
    fast.save_pretrained(directory)
    torch.manual_seed(0)
    model_config = transformers.DistilBertConfig(
        vocab_size=len(fast), dim=32, n_layers=1, n_heads=2, hidden_dim=64, max_position_embeddings=256, num_labels=2
    )
    transformers.DistilBertForSequenceClassification(model_config).save_pretrained(directory)
    return str(directory)


@pytest.fixture(autouse=True)
def clean_model_dir():
    shutil.rmtree(b2_distilbert.MODEL_DIR, ignore_errors=True)
    b2_distilbert._cache["key"] = None
    yield
    shutil.rmtree(b2_distilbert.MODEL_DIR, ignore_errors=True)
    b2_distilbert._cache["key"] = None


@pytest.fixture(scope="module")
def trained(tiny_backbone):
    import pytest as _pytest

    patch = _pytest.MonkeyPatch()
    patch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 2)
    patch.setattr(config, "B1_MIN_VALIDATION_LABELS_PER_CLASS", 1)
    try:
        split = fixture_split()
        backbone = b2_train.Backbone(tiny_backbone)
        return split, backbone, b2_train.train(*split, {}, backbone, "cpu", max_epochs=2)
    finally:
        patch.undo()


# --- inputs ---------------------------------------------------------------------------------------


def test_context_window_uses_section_and_neighbours():
    rows = [
        {"document_id": "d", "span_id": f"d:p01:b001:{i:04d}", "text": t, "section": "3.1 Power"}
        for i, t in enumerate(["First.", "Second.", "Third."], start=1)
    ]
    contexts = context_windows(list(reversed(rows)))  # order comes from the span id, not the list
    assert contexts["d:p01:b001:0002"] == "Section: 3.1 Power | Before: First. | After: Third."
    assert contexts["d:p01:b001:0001"] == "Section: 3.1 Power | After: Second."


def test_passage_is_kept_and_context_truncated_first(tiny_backbone):
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_backbone)
    text = "The relay shall open within 50 ms."
    passage_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    encoded = b2_train.encode(tokenizer, text, "context words " * 200, max_length=32)
    assert len(encoded["input_ids"]) == 32 and encoded["input_ids"][1 : 1 + len(passage_ids)] == passage_ids
    long_text = "shall " * 100
    encoded = b2_train.encode(tokenizer, long_text, "some context", max_length=32)
    assert len(encoded["input_ids"]) == 32 and tokenizer.sep_token_id not in encoded["input_ids"][1:-1]  # context dropped


def test_weights_are_never_downloaded_without_approval(tmp_path):
    backbone = b2_train.Backbone("distilbert-base-uncased", allow_download=False, cache_dir=tmp_path)
    with pytest.raises(b2_train.WeightsNotAvailable, match="--allow-download"):
        backbone.tokenizer()
    assert not any(tmp_path.rglob("*.safetensors")) and not any(tmp_path.rglob("*.bin"))


# --- training -------------------------------------------------------------------------------------


def test_training_refuses_test_and_too_few_labels(tiny_backbone, monkeypatch):
    backbone = b2_train.Backbone(tiny_backbone)
    train, validation = fixture_split()
    test_row = LabeledPassage("x:p01:b001:0001", "doc_t", "test", False, "The valve shall close.", True)
    with pytest.raises(ValueError, match="only train documents"):
        b2_train.train(train + [test_row], validation, {}, backbone)
    with pytest.raises(ValueError, match="only validation documents"):
        b2_train.train(train, validation + [test_row], {}, backbone)
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 10)
    with pytest.raises(ValueError, match="Too few real gold labels"):
        b2_train.train(train, validation, {}, backbone)


def test_epochs_and_threshold_chosen_on_validation_and_logged(trained):
    (train, validation), backbone, (_, _, run_config, snapshot) = trained
    chosen = run_config["chosen"]
    assert chosen["epochs"] in (1, 2) and chosen["threshold"] in b2_distilbert.THRESHOLD_GRID
    assert len(run_config["grid"]) == 2 * len(b2_distilbert.THRESHOLD_GRID)
    assert chosen["cv_f1"] == max(row["f1"] for row in run_config["grid"])
    assert set(snapshot["training_labels"]) == {p.span_id for p in train}
    assert set(snapshot["validation_scores"]) == {p.span_id for p in validation}
    assert run_config["seed"] == b2_distilbert.SEED
    assert run_config["backbone"]["resolved_revision"] == "local"
    assert run_config["hyperparameters"]["max_epochs"] == 2
    assert run_config["selection"]["documents"] == sorted({p.document_id for p in validation})
    assert {"torch", "transformers", "device"} <= set(run_config["environment"])


def test_training_is_reproducible(trained):
    split, backbone, (_, _, run_config, snapshot) = trained
    _, _, again_config, again_snapshot = b2_train.train(*split, {}, backbone, "cpu", max_epochs=2)
    assert again_config["chosen"] == run_config["chosen"]
    scores = lambda snap: [round(snap["validation_scores"][s]["score"], 6) for s in sorted(snap["validation_scores"])]  # noqa: E731
    assert scores(again_snapshot) == scores(snapshot)


def test_saved_model_is_checked_against_its_manifest(trained):
    _, _, (model, tokenizer, run_config, snapshot) = trained
    manifest = b2_train.save(model, tokenizer, run_config, snapshot)
    loaded = b2_distilbert.load()
    assert loaded is not None and loaded.manifest["manifest_hash"] == manifest["manifest_hash"]
    weights = next((b2_distilbert.MODEL_DIR / b2_distilbert.WEIGHTS).glob("*.safetensors"))
    weights.write_bytes(weights.read_bytes() + b"x")
    b2_distilbert._cache["key"] = None
    with pytest.raises(ModelIntegrityError):
        b2_distilbert.load()


# --- prediction and evaluation --------------------------------------------------------------------


def test_b2_predictions_feed_the_evaluation_module(trained, monkeypatch):
    monkeypatch.setattr(config, "B1_MIN_LABELS_PER_CLASS", 1)  # the sample is small; this checks wiring, not results
    _, _, (model, tokenizer, run_config, oof) = trained
    document = client.post("/api/documents", files={"file": ("spec.pdf", build_sample_pdf(), "application/pdf")}).json()["document"]
    doc_id = document["id"]
    try:
        passages = client.get(f"/api/documents/{doc_id}/passages").json()
        for p in passages:
            client.put(f"/api/passages/{p['span_id']}/label", json={"label": "requirement" if p["detected"] else "non_requirement"})
        store.set_partition(doc_id, "test")  # stands in for a split manifest
        b2_train.save(model, tokenizer, run_config, oof)

        learned = client.get("/api/evaluation").json()["learned"]
        assert learned["methods"]["b2"]["status"] == "ok"
        assert learned["partitions"]["test"]["status"] == "no_predictions"  # no stored scores yet
        assert any("engireq.b2 predict" in w for w in learned["warnings"])

        stored = b2_train.predict(store.all_for_evaluation(None)["passages"], "cpu")
        assert set(stored["scores"]) >= {p["span_id"] for p in passages}
        test = client.get("/api/evaluation").json()["learned"]["partitions"]["test"]
        assert test["status"] == "ok" and "b2" in test["methods"]
        assert test["metrics"]["b2"]["detection"]["labeled"] == len(passages)
        calibration = test["calibration"]["b2"]
        assert calibration["n"] == len(passages) and sum(row["count"] for row in calibration["reliability"]) == len(passages)

        # A retrained model invalidates the stored scores: they carry the old manifest hash.
        b2_train.save(model, tokenizer, {**run_config, "seed": run_config["seed"] + 1}, oof)
        assert client.get("/api/evaluation").json()["learned"]["partitions"]["test"]["status"] == "no_predictions"
    finally:
        client.delete(f"/api/documents/{doc_id}")
