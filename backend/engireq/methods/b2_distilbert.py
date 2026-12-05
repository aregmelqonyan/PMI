"""B2: a fine-tuned DistilBERT binary requirement detector (proposal section 4.6). Artifacts and evaluation side.

This module does not import PyTorch: the app and the evaluation module read B2's saved config, out-of-fold scores
and stored predictions only. Training and prediction live in ``b2_train`` and need the optional B2 dependencies
(``requirements-b2.txt``).

Input: the passage text as the first segment, and a context window (section header, previous and next passage) as
the second. Output: the probability of "requirement" and a label from the threshold chosen on validation.

Data use is the same as B1: fine-tuning on real train documents, the number of epochs and the threshold chosen on
the validation split, test documents never read. Train documents are not scored; other documents use the scores
that ``predict`` computed and stored, each tied to the manifest hash of the model and to a hash of the exact input
text, so stale scores are never used.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from .. import store
from .base import ModelIntegrityError, PassageDecision, decide_without_leakage  # noqa: F401  (re-exported)
from .dataset import context_windows

METHOD_VERSION = "B2-distilbert@0.1.0"
DEFAULT_BACKBONE = os.environ.get("ENGIREQ_B2_BACKBONE", "distilbert-base-uncased")
DEFAULT_REVISION = os.environ.get("ENGIREQ_B2_REVISION", "main")
SEED = 13
THRESHOLD_GRID = tuple(round(0.1 * i, 1) for i in range(1, 10))
HYPERPARAMETERS: dict[str, Any] = {
    "max_length": 192,
    "batch_size": 16,
    "learning_rate": 3e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_epochs": 4,
    "grad_clip_norm": 1.0,
    "context_chars": 400,
    "loss": "cross-entropy, balanced class weights",
    "optimizer": "AdamW, linear warmup then linear decay",
}
MODEL_DIR = store.DATA_DIR / "models" / "b2"
HF_CACHE = store.DATA_DIR / "hf_cache"
WEIGHTS = "model"  # directory with the fine-tuned model and tokenizer
CONFIG, OOF, MANIFEST, PREDICTIONS = "config.json", "oof.json", "manifest.json", "predictions.json"


def input_hash(text: str, context: str) -> str:
    """Identifies the exact model input, so a stored score is only used for the input it was computed on."""
    return hashlib.sha256(json.dumps([text, context], ensure_ascii=False).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_files(directory: Path) -> list[str]:
    """Every file the manifest covers: config, training snapshot and model weights."""
    weights = sorted(str(p.relative_to(directory)) for p in (directory / WEIGHTS).rglob("*") if p.is_file())
    return [CONFIG, OOF] + weights


def manifest_hash(manifest: dict[str, Any]) -> str:
    """Hash over everything that defines the run; the creation time is left out."""
    core = {k: v for k, v in manifest.items() if k not in ("created_at", "manifest_hash")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def write_manifest(directory: Path, run_config: dict[str, Any], created_at: str) -> dict[str, Any]:
    """Hash every artifact file and write the manifest last."""
    manifest: dict[str, Any] = {
        "method": run_config["method"],
        "created_at": created_at,
        "data_fingerprint": run_config["training"]["data_fingerprint"],
        "files": {name: _sha256(directory / name) for name in artifact_files(directory)},
    }
    manifest["manifest_hash"] = manifest_hash(manifest)
    temporary = directory / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, directory / MANIFEST)
    return manifest


class B2Model:
    """B2 as saved: settings, training snapshot and stored predictions. Needs no PyTorch."""

    def __init__(self, directory: Path, run_config: dict[str, Any], oof: dict[str, Any], manifest: dict[str, Any]):
        self.directory = directory
        self.config = run_config
        self.training_labels = oof.get("training_labels", {})
        self.manifest = manifest
        self.threshold = float(run_config["chosen"]["threshold"])
        self.training_documents = set(run_config["training"]["documents"])
        self.selection_documents = set(run_config.get("selection", {}).get("documents", []))

    def predictions(self) -> dict[str, dict[str, Any]]:
        """Stored scores for documents B2 was not trained on, if they were made by this exact model."""
        path = self.directory / PREDICTIONS
        if not path.is_file():
            return {}
        stored = json.loads(path.read_text(encoding="utf-8"))
        return stored["scores"] if stored.get("manifest_hash") == self.manifest["manifest_hash"] else {}

    def decide(self, passages: list[dict], partition_of: dict[str, str]) -> tuple[dict[str, PassageDecision], dict[str, int]]:
        """Decisions without leakage (see ``base.decide_without_leakage``). ``passages`` must include every passage of
        each document, because the context window uses neighbouring passages."""
        stored = self.predictions()
        contexts = context_windows(passages, self.config["hyperparameters"]["context_chars"])

        def score_unseen(unseen: list[dict]) -> list[Optional[float]]:
            scores: list[Optional[float]] = []
            for p in unseen:
                entry = stored.get(p["span_id"])
                ok = entry is not None and entry["input_sha256"] == input_hash(p["text"], contexts.get(p["span_id"], ""))
                scores.append(float(entry["score"]) if ok else None)
            return scores

        return decide_without_leakage(passages, partition_of, self.training_documents, self.selection_documents, self.threshold, "B2", score_unseen)

    def summary(self) -> dict[str, Any]:
        """Model facts shown in evaluation: version, manifest, backbone, settings and data size."""
        chosen, training, backbone = self.config["chosen"], self.config["training"], self.config["backbone"]
        return {
            "method": self.config["method"],
            "created_at": self.manifest["created_at"],
            "manifest_hash": self.manifest["manifest_hash"],
            "settings": {
                "backbone": backbone["name"],
                "revision": backbone["resolved_revision"],
                "epochs": chosen["epochs"],
                "threshold": chosen["threshold"],
                "seed": self.config["seed"],
            },
            "cv_f1": chosen["cv_f1"],
            "validation": self.config["search"]["validation"],
            "training_documents": len(training["documents"]),
            "training_passages": training["passages"],
        }


_cache: dict[str, Any] = {"key": None, "model": None}


def load(directory: Path = MODEL_DIR) -> Optional[B2Model]:
    """The saved model, or None when B2 has not been trained. Raises ModelIntegrityError on a hash mismatch."""
    manifest_path = directory / MANIFEST
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = [manifest_path] + [directory / name for name in manifest["files"]]
    if not all(p.is_file() for p in paths):
        raise ModelIntegrityError("Some B2 files listed in the manifest are missing. Retrain B2.")
    key = (str(directory),) + tuple(p.stat().st_mtime_ns for p in paths)
    if _cache["key"] != key:
        if set(manifest["files"]) != set(artifact_files(directory)):
            raise ModelIntegrityError("The B2 model directory has files that are not in its manifest. Retrain B2.")
        for name, expected in manifest["files"].items():
            if _sha256(directory / name) != expected:
                raise ModelIntegrityError(f"{name} does not match its manifest hash. Retrain B2.")
        if manifest_hash(manifest) != manifest["manifest_hash"]:
            raise ModelIntegrityError("The B2 manifest has been altered. Retrain B2.")
        run_config = json.loads((directory / CONFIG).read_text(encoding="utf-8"))
        oof = json.loads((directory / OOF).read_text(encoding="utf-8"))
        _cache["model"] = B2Model(directory, run_config, oof, manifest)
        _cache["key"] = key
    return _cache["model"]
