"""B1: TF-IDF features and class-weighted logistic regression for requirement detection (proposal section 4.6).

B1 only decides whether a passage is a requirement. Record fields for the passages it selects come from B0's fixed
slot extractor (``methods.base.detector_records``), so B1 returns the same schema and only detection differs.

Data use (whole documents, from the split manifest):
- Fitting uses real train documents only.
- Regularization C, the n-gram feature set and the decision threshold are chosen together on the validation split,
  by the highest F1 for the requirement class. The model kept is the one fitted on train with the chosen settings.
- Test documents are never read for fitting or choosing. Train documents are not scored in evaluation (the model has
  seen them); validation scores are optimistic because they chose the settings; only test scores are evidence.

Artifacts (``data/models/b1/``): model.joblib, config.json, oof.json (the training labels and validation scores of
this run) and manifest.json. The manifest holds the SHA-256 of each file plus the data fingerprint; its own hash
identifies the run, and loading refuses files that do not match it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .. import config, store
from .base import ModelIntegrityError, PassageDecision, decide_without_leakage
from .dataset import TRAINING_PARTITION, VALIDATION_PARTITION, LabeledPassage, check_training_data

METHOD_VERSION = "B1-tfidf-lr@0.2.0"
SEED = 0
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
# Ordered from simplest to richest; ties in validation F1 keep the simpler set.
FEATURE_SETS: dict[str, dict[str, Any]] = {
    "word_1_1": {"word_ngrams": [1, 1], "char_ngrams": None},
    "word_1_2": {"word_ngrams": [1, 2], "char_ngrams": None},
    "word_1_2+char_3_5": {"word_ngrams": [1, 2], "char_ngrams": [3, 5]},
}
THRESHOLD_GRID = tuple(round(0.1 * i, 1) for i in range(1, 10))
MODEL_DIR = store.DATA_DIR / "models" / "b1"
FILES = {"model": "model.joblib", "config": "config.json", "oof": "oof.json"}
MANIFEST = "manifest.json"


def build_pipeline(features: str, c: float) -> Pipeline:
    """TF-IDF features (word, optionally character n-grams) and class-weighted logistic regression."""
    spec = FEATURE_SETS[features]
    parts: list[tuple[str, TfidfVectorizer]] = [("word", TfidfVectorizer(lowercase=True, ngram_range=tuple(spec["word_ngrams"]), sublinear_tf=True))]
    if spec["char_ngrams"]:
        parts.append(("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=tuple(spec["char_ngrams"]), sublinear_tf=True)))
    classifier = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=SEED)
    return Pipeline([("features", FeatureUnion(parts)), ("classifier", classifier)])


def _confusion(gold: list[bool], predicted: list[bool]) -> dict[str, int]:
    pairs = list(zip(gold, predicted, strict=False))
    return {
        "tp": sum(g and p for g, p in pairs),
        "fp": sum(p and not g for g, p in pairs),
        "fn": sum(g and not p for g, p in pairs),
        "tn": sum(not g and not p for g, p in pairs),
    }


def fingerprint(passages: list[LabeledPassage]) -> str:
    """Hash of the exact (span, text, label) triples a model was trained on."""
    digest = hashlib.sha256()
    for p in sorted(passages, key=lambda x: x.span_id):
        digest.update(json.dumps([p.span_id, p.document_id, p.text, p.label], ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def train(train_passages: list[LabeledPassage], validation_passages: list[LabeledPassage]) -> tuple[Pipeline, dict[str, Any], dict[str, Any]]:
    """Fit every setting on train, choose C, features and threshold on validation, and keep the chosen model.

    Returns (model, config, snapshot), where the snapshot holds the training labels and the validation scores.
    """
    from ..metrics import prf  # local import keeps metric code in one place

    check_training_data(train_passages, validation_passages)
    texts, labels = [p.text for p in train_passages], [p.label for p in train_passages]
    val_texts, val_labels = [p.text for p in validation_passages], [p.label for p in validation_passages]

    grid: list[dict[str, Any]] = []
    best: Optional[tuple[tuple, dict[str, Any], Pipeline, list[float]]] = None
    for f_index, features in enumerate(FEATURE_SETS):
        for c_index, c in enumerate(C_GRID):
            model = build_pipeline(features, c).fit(texts, labels)
            positive = list(model.classes_).index(True)
            scores = [float(x) for x in model.predict_proba(val_texts)[:, positive]]
            for threshold in THRESHOLD_GRID:
                confusion = _confusion(val_labels, [s >= threshold for s in scores])
                metrics = prf(confusion["tp"], confusion["fp"], confusion["fn"])
                row = {"features": features, "C": c, "threshold": threshold, "confusion": confusion, **metrics}
                grid.append(row)
                f1 = metrics["f1"] if metrics["f1"] is not None else -1.0
                # Highest F1; ties keep simpler features, smaller C (stronger regularization), threshold nearest 0.5.
                key = (f1, -f_index, -c_index, -abs(threshold - 0.5))
                if best is None or key > best[0]:
                    best = (key, row, model, scores)
    assert best is not None
    _, chosen, model, validation_scores = best

    run_config = {
        "method": METHOD_VERSION,
        "demo": config.DEMO,
        "seed": SEED,
        "classifier": "LogisticRegression(class_weight=balanced, solver=liblinear)",
        "search": {
            "feature_sets": FEATURE_SETS,
            "C_grid": list(C_GRID),
            "threshold_grid": list(THRESHOLD_GRID),
            "validation": "the validation split (whole documents)",
            "selection": "highest validation F1 (requirement class); ties keep simpler features, smaller C, threshold nearest 0.5",
        },
        "chosen": {
            "features": chosen["features"],
            "C": chosen["C"],
            "threshold": chosen["threshold"],
            "cv_f1": chosen["f1"],
            "cv_precision": chosen["precision"],
            "cv_recall": chosen["recall"],
        },
        "grid": grid,
        "training": {
            "partition": TRAINING_PARTITION,
            "documents": sorted({p.document_id for p in train_passages}),
            "passages": len(train_passages),
            "label_counts": {"requirement": sum(labels), "non_requirement": len(labels) - sum(labels)},
            "data_fingerprint": fingerprint(train_passages + validation_passages),
            "minimums": {
                "train_documents": config.B1_MIN_TRAIN_DOCUMENTS,
                "labels_per_class": config.B1_MIN_LABELS_PER_CLASS,
                "validation_labels_per_class": config.B1_MIN_VALIDATION_LABELS_PER_CLASS,
            },
        },
        "selection": {
            "partition": VALIDATION_PARTITION,
            "documents": sorted({p.document_id for p in validation_passages}),
            "passages": len(validation_passages),
        },
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    snapshot = {
        "training_labels": {p.span_id: p.label for p in train_passages},
        "validation_scores": {p.span_id: {"score": s, "label": p.label} for p, s in zip(validation_passages, validation_scores, strict=False)},
    }
    return model, run_config, snapshot


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_hash(manifest: dict[str, Any]) -> str:
    """Hash over everything that defines the run; the creation time is left out."""
    core = {k: v for k, v in manifest.items() if k not in ("created_at", "manifest_hash")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def save(model: Pipeline, run_config: dict[str, Any], oof: dict[str, Any], directory: Path = MODEL_DIR) -> dict[str, Any]:
    """Write the artifacts and the manifest last, so a half-written run never looks complete."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST).unlink(missing_ok=True)
    joblib.dump(model, directory / FILES["model"])
    (directory / FILES["config"]).write_text(json.dumps(run_config, indent=1, sort_keys=True), encoding="utf-8")
    (directory / FILES["oof"]).write_text(json.dumps(oof, sort_keys=True), encoding="utf-8")
    manifest: dict[str, Any] = {
        "method": run_config["method"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_fingerprint": run_config["training"]["data_fingerprint"],
        "files": {name: _sha256(directory / name) for name in FILES.values()},
    }
    manifest["manifest_hash"] = _manifest_hash(manifest)
    temporary = directory / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, directory / MANIFEST)
    return manifest


class B1Model:
    def __init__(self, pipeline: Pipeline, run_config: dict[str, Any], oof: dict[str, Any], manifest: dict[str, Any]):
        self.pipeline = pipeline
        self.config = run_config
        self.training_labels = oof.get("training_labels", {})
        self.manifest = manifest
        self.threshold = float(run_config["chosen"]["threshold"])
        self.training_documents = set(run_config["training"]["documents"])
        self.selection_documents = set(run_config.get("selection", {}).get("documents", []))

    def scores(self, texts: list[str]) -> list[float]:
        """Probability of 'requirement' for each text."""
        if not texts:
            return []
        positive = list(self.pipeline.classes_).index(True)
        return [float(s) for s in self.pipeline.predict_proba(texts)[:, positive]]

    def decide(self, passages: list[dict], partition_of: dict[str, str]) -> tuple[dict[str, PassageDecision], dict[str, int]]:
        """Decisions without leakage (see ``base.decide_without_leakage``); unseen documents use the final model."""
        return decide_without_leakage(
            passages,
            partition_of,
            self.training_documents,
            self.selection_documents,
            self.threshold,
            "B1",
            lambda unseen: list(self.scores([p["text"] for p in unseen])),
        )

    def summary(self) -> dict[str, Any]:
        """Model facts shown in evaluation: version, manifest, settings, validation F1 and data size."""
        chosen, training = self.config["chosen"], self.config["training"]
        return {
            "method": self.config["method"],
            "created_at": self.manifest["created_at"],
            "manifest_hash": self.manifest["manifest_hash"],
            "settings": {"features": chosen["features"], "C": chosen["C"], "threshold": chosen["threshold"]},
            "cv_f1": chosen["cv_f1"],
            "validation": self.config["search"]["validation"],
            "training_documents": len(training["documents"]),
            "training_passages": training["passages"],
        }


_cache: dict[str, Any] = {"key": None, "model": None}


def load(directory: Path = MODEL_DIR) -> Optional[B1Model]:
    """The saved model, or None when B1 has not been trained. Raises ModelIntegrityError on a hash mismatch."""
    manifest_path = directory / MANIFEST
    if not manifest_path.is_file():
        return None
    paths = [manifest_path] + [directory / name for name in FILES.values()]
    if not all(p.is_file() for p in paths):
        raise ModelIntegrityError("Some B1 files listed in the manifest are missing. Retrain B1.")
    key = (str(directory),) + tuple(p.stat().st_mtime_ns for p in paths)
    if _cache["key"] != key:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            if _sha256(directory / name) != expected:
                raise ModelIntegrityError(f"{name} does not match its manifest hash. Retrain B1.")
        if _manifest_hash(manifest) != manifest["manifest_hash"]:
            raise ModelIntegrityError("The B1 manifest has been altered. Retrain B1.")
        run_config = json.loads((directory / FILES["config"]).read_text(encoding="utf-8"))
        oof = json.loads((directory / FILES["oof"]).read_text(encoding="utf-8"))
        _cache["model"] = B1Model(joblib.load(directory / FILES["model"]), run_config, oof, manifest)
        _cache["key"] = key
    return _cache["model"]
