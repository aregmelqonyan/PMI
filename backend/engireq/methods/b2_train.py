"""B2 training and prediction (needs the optional dependencies in requirements-b2.txt: PyTorch, Transformers).

Model selection: the model is fine-tuned on the train split for up to ``max_epochs``. After every epoch the
validation split is scored, and the epoch and threshold with the highest validation F1 (requirement class) are
chosen; the weights after that epoch are the ones kept. The test split is never read.

Pretrained weights are read from the local cache only, unless ``allow_download`` is set explicitly.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional
from collections.abc import Callable

import numpy as np
import tokenizers
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .. import config
from ..metrics import prf
from .b1_tfidf import fingerprint
from .b2_distilbert import (
    CONFIG,
    DEFAULT_BACKBONE,
    DEFAULT_REVISION,
    HF_CACHE,
    HYPERPARAMETERS,
    MANIFEST,
    METHOD_VERSION,
    MODEL_DIR,
    OOF,
    PREDICTIONS,
    SEED,
    THRESHOLD_GRID,
    WEIGHTS,
    input_hash,
    write_manifest,
)
from .dataset import TRAINING_PARTITION, VALIDATION_PARTITION, LabeledPassage, check_training_data, context_windows

transformers.logging.set_verbosity_error()


class WeightsNotAvailable(RuntimeError):
    """Pretrained weights are not in the local cache and downloading was not allowed."""


def seed_everything(seed: int) -> None:
    """Fix every random source used in training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(requested: str) -> str:
    """The torch device to use: cpu, cuda, or the best available for 'auto'."""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but no CUDA GPU is available.")
    return requested


class Backbone:
    """The pretrained encoder: a Hugging Face model id with a revision, or a local directory."""

    def __init__(self, name: str = DEFAULT_BACKBONE, revision: str = DEFAULT_REVISION, allow_download: bool = False, cache_dir: Path = HF_CACHE):
        self.name = name
        self.revision = revision
        self.allow_download = allow_download
        self.cache_dir = cache_dir
        self.resolved_revision: Optional[str] = None

    def _kwargs(self) -> dict[str, Any]:
        if Path(self.name).is_dir():
            return {}
        return {"revision": self.revision, "cache_dir": str(self.cache_dir), "local_files_only": not self.allow_download}

    def tokenizer(self) -> Any:
        """The backbone's tokenizer, from the local cache unless downloading was allowed."""
        try:
            return AutoTokenizer.from_pretrained(self.name, **self._kwargs())
        except OSError as error:
            raise WeightsNotAvailable(self._missing(error)) from error

    def new_model(self) -> Any:
        """A fresh classification model from the pretrained backbone; records the resolved revision."""
        try:
            model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=2, **self._kwargs())
        except OSError as error:
            raise WeightsNotAvailable(self._missing(error)) from error
        self.resolved_revision = getattr(model.config, "_commit_hash", None) or ("local" if Path(self.name).is_dir() else self.revision)
        return model

    def _missing(self, error: Exception) -> str:
        if self.allow_download:
            return f"Could not load {self.name}@{self.revision}: {error}"
        return (
            f"The pretrained weights for {self.name}@{self.revision} are not in {self.cache_dir}. "
            "Downloading needs explicit approval: rerun with --allow-download."
        )


def encode(tokenizer: Any, text: str, context: str, max_length: int) -> dict[str, list[int]]:
    """Passage first, context second. The context is truncated first; if the passage alone fills the budget, the
    context is dropped and only then is the passage truncated."""
    passage_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    if context and passage_tokens + 3 + 8 <= max_length:
        return dict(tokenizer(text, context, truncation="only_second", max_length=max_length))
    return dict(tokenizer(text, truncation=True, max_length=max_length))


def _batch(tokenizer: Any, encodings: list[dict], device: str) -> dict[str, torch.Tensor]:
    padded = tokenizer.pad(encodings, return_tensors="pt")
    return {k: padded[k].to(device) for k in tokenizer.model_input_names if k in padded}


@torch.no_grad()
def score(model: Any, tokenizer: Any, encodings: list[dict], device: str, batch_size: int = 32) -> list[float]:
    """Probability of "requirement" for each encoded input."""
    model.eval()
    scores: list[float] = []
    for start in range(0, len(encodings), batch_size):
        logits = model(**_batch(tokenizer, encodings[start : start + batch_size], device)).logits
        scores += torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
    return scores


def fine_tune(
    backbone: Backbone,
    tokenizer: Any,
    encodings: list[dict],
    labels: list[bool],
    epochs: int,
    device: str,
    on_epoch: Optional[Callable[[int, Any], None]] = None,
) -> Any:
    """Fine-tune a fresh copy of the backbone. The seed is reset first, so every run starts identically."""
    hp = HYPERPARAMETERS
    seed_everything(SEED)
    model = backbone.new_model().to(device)
    targets = torch.tensor([int(y) for y in labels])
    positives = int(targets.sum())
    weights = torch.tensor([len(labels) / (2 * (len(labels) - positives)), len(labels) / (2 * positives)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    steps = math.ceil(len(labels) / hp["batch_size"]) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(hp["warmup_ratio"] * steps), steps)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
        for start in range(0, len(order), hp["batch_size"]):
            index = order[start : start + hp["batch_size"]]
            logits = model(**_batch(tokenizer, [encodings[i] for i in index], device)).logits
            loss = loss_fn(logits, targets[index].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if on_epoch:
            on_epoch(epoch, model)
    return model


def train(
    train_passages: list[LabeledPassage],
    validation_passages: list[LabeledPassage],
    contexts: dict[str, str],
    backbone: Backbone,
    device: str = "cpu",
    max_epochs: Optional[int] = None,
    log: Callable[[str], None] = lambda _: None,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Returns (model, tokenizer, config, snapshot). Raises ValueError on unusable training data."""
    import copy

    check_training_data(train_passages, validation_passages)
    hp = {**HYPERPARAMETERS, "max_epochs": max_epochs or HYPERPARAMETERS["max_epochs"]}
    tokenizer = backbone.tokenizer()

    def encode_all(rows: list[LabeledPassage]) -> list[dict]:
        return [encode(tokenizer, p.text, contexts.get(p.span_id, ""), hp["max_length"]) for p in rows]

    train_enc, val_enc = encode_all(train_passages), encode_all(validation_passages)
    labels, val_labels = [p.label for p in train_passages], [p.label for p in validation_passages]
    grid: list[dict[str, Any]] = []
    best: dict[str, Any] = {"key": None}

    def on_epoch(epoch: int, model) -> None:
        scores = score(model, tokenizer, val_enc, device)
        for threshold in THRESHOLD_GRID:
            predicted = [s >= threshold for s in scores]
            tp = sum(p and y for p, y in zip(predicted, val_labels, strict=False))
            fp = sum(p and not y for p, y in zip(predicted, val_labels, strict=False))
            fn = sum(y and not p for p, y in zip(predicted, val_labels, strict=False))
            metrics = prf(tp, fp, fn)
            row = {
                "epochs": epoch,
                "threshold": threshold,
                "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": len(val_labels) - tp - fp - fn},
                **metrics,
            }
            grid.append(row)
            f1 = metrics["f1"] if metrics["f1"] is not None else -1.0
            key = (f1, -epoch, -abs(threshold - 0.5))  # ties keep fewer epochs and a threshold nearest 0.5
            if best["key"] is None or key > best["key"]:
                if best.get("row", {}).get("epochs") != epoch:
                    best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best.update(key=key, row=row, scores=scores)
        log(f"epoch {epoch}/{hp['max_epochs']}: best validation F1 so far {best['row']['f1']}")

    log(f"fine-tuning on {len(train_passages)} train passages, validating on {len(validation_passages)} after each epoch")
    model = fine_tune(backbone, tokenizer, train_enc, labels, hp["max_epochs"], device, on_epoch)
    model.load_state_dict(best["state"])  # the weights after the chosen epoch
    chosen = best["row"]
    log(f"chosen: {chosen['epochs']} epoch(s), threshold {chosen['threshold']}")

    run_config = {
        "method": METHOD_VERSION,
        "demo": config.DEMO,
        "seed": SEED,
        "backbone": {"name": backbone.name, "requested_revision": backbone.revision, "resolved_revision": backbone.resolved_revision},
        "hyperparameters": hp,
        "input": "passage text, then 'Section | Before | After' context window; the context is truncated first",
        "search": {
            "epochs": list(range(1, hp["max_epochs"] + 1)),
            "threshold_grid": list(THRESHOLD_GRID),
            "validation": "the validation split (whole documents), scored after every epoch",
            "selection": "highest validation F1 (requirement class); ties keep fewer epochs, threshold nearest 0.5",
        },
        "chosen": {
            "epochs": chosen["epochs"],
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
        },
        "selection": {
            "partition": VALIDATION_PARTITION,
            "documents": sorted({p.document_id for p in validation_passages}),
            "passages": len(validation_passages),
        },
        "environment": {
            "device": device,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "numpy": np.__version__,
            "deterministic_algorithms": True,
        },
    }
    snapshot = {
        "training_labels": {p.span_id: p.label for p in train_passages},
        "validation_scores": {p.span_id: {"score": s, "label": p.label} for p, s in zip(validation_passages, best["scores"], strict=False)},
    }
    return model, tokenizer, run_config, snapshot


def save(model: Any, tokenizer: Any, run_config: dict[str, Any], oof: dict[str, Any], directory: Path = MODEL_DIR) -> dict[str, Any]:
    """Write the artifacts; the manifest is written last, so a half-written run never looks complete."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in (MANIFEST, PREDICTIONS):
        (directory / name).unlink(missing_ok=True)  # old predictions belong to the old model
    shutil.rmtree(directory / WEIGHTS, ignore_errors=True)
    model.save_pretrained(directory / WEIGHTS, safe_serialization=True)
    tokenizer.save_pretrained(directory / WEIGHTS)
    (directory / CONFIG).write_text(json.dumps(run_config, indent=1, sort_keys=True), encoding="utf-8")
    (directory / OOF).write_text(json.dumps(oof, sort_keys=True), encoding="utf-8")
    return write_manifest(directory, run_config, datetime.now(UTC).isoformat(timespec="seconds"))


def predict(passages: list[dict], device: str = "cpu", directory: Path = MODEL_DIR, batch_size: int = 32) -> dict[str, Any]:
    """Score every passage of the documents B2 was not trained on and store the scores next to the model.

    ``passages`` must include every passage of each document (the context window uses neighbours).
    """
    from .b2_distilbert import load

    saved = load(directory)
    if saved is None:
        raise RuntimeError("B2 has not been trained.")
    hp = saved.config["hyperparameters"]
    tokenizer = AutoTokenizer.from_pretrained(directory / WEIGHTS, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(directory / WEIGHTS, local_files_only=True).to(device)
    targets = [p for p in passages if p["document_id"] not in saved.training_documents]
    contexts = context_windows(passages, hp["context_chars"])
    encodings = [encode(tokenizer, p["text"], contexts.get(p["span_id"], ""), hp["max_length"]) for p in targets]
    scores = score(model, tokenizer, encodings, device, batch_size)
    stored = {
        "manifest_hash": saved.manifest["manifest_hash"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": device,
        "scores": {
            p["span_id"]: {"score": s, "input_sha256": input_hash(p["text"], contexts.get(p["span_id"], ""))}
            for p, s in zip(targets, scores, strict=False)
        },
    }
    temporary = directory / (PREDICTIONS + ".tmp")
    temporary.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")
    os.replace(temporary, directory / PREDICTIONS)
    return stored
