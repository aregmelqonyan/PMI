"""B2 command line: fine-tune, predict with and evaluate the DistilBERT requirement detector.

Usage, from backend/ (train and predict need: .venv/bin/python -m pip install -r requirements-b2.txt):

    .venv/bin/python -m engireq.b2 train [--device cpu|cuda|auto] [--allow-download] [--max-epochs N]
    .venv/bin/python -m engireq.b2 predict [--device cpu|cuda|auto]
    .venv/bin/python -m engireq.b2 evaluate [--split train|validation|test|unassigned|all] [--json results.json]

All commands open the database read-only. ``train`` fine-tunes on real train labels, chooses epochs and threshold
on validation, and writes the model to
data/models/b2/. Pretrained weights are read from data/hf_cache/ and are downloaded only with --allow-download.
``predict`` scores, on CPU by default, every passage of the documents B2 was not trained on, and stores the scores
next to the model. ``evaluate`` reports B0 and the learned detectors per split, with calibration reported separately.
Training stops, and nothing is reported, when there are too few real gold labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from . import config, store
from .methods import b2_distilbert
from .methods.dataset import context_windows, passages_for_documents, training_set, validation_set
from .report import print_report

INSTALL_HINT = "B2 needs PyTorch and Transformers: .venv/bin/python -m pip install -r requirements-b2.txt"


def _no_database() -> bool:
    if store.DB_PATH.is_file():
        return False
    print(f"No database at {store.DB_PATH}.", file=sys.stderr)
    return True


def train_command(device: str, allow_download: bool, max_epochs: Optional[int]) -> int:
    """Fine-tune B2 from the database and save it; returns the process exit code."""
    if _no_database():
        return 1
    train, validation = training_set(), validation_set()
    from .methods.dataset import check_training_data

    try:
        check_training_data(train, validation)  # before importing PyTorch, so too few labels stop at once
    except ValueError as error:
        print(f"B2 was not trained. {error}", file=sys.stderr)
        return 1
    try:
        from .methods import b2_train
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 1
    contexts = context_windows(passages_for_documents({p.document_id for p in train + validation}), b2_distilbert.HYPERPARAMETERS["context_chars"])
    backbone = b2_train.Backbone(allow_download=allow_download)
    try:
        resolved = b2_train.resolve_device(device)
        model, tokenizer, run_config, oof = b2_train.train(
            train, validation, contexts, backbone, resolved, max_epochs, log=lambda line: print(line, flush=True)
        )
    except (ValueError, RuntimeError) as error:
        print(f"B2 was not trained. {error}", file=sys.stderr)
        return 1
    manifest = b2_train.save(model, tokenizer, run_config, oof)
    chosen, training = run_config["chosen"], run_config["training"]
    print(
        f"{run_config['method']} ({run_config['backbone']['name']} @ {run_config['backbone']['resolved_revision']}) trained on "
        f"{training['passages']} passages from {len(training['documents'])} train documents, seed {run_config['seed']}, {resolved}."
    )
    print(f"Chosen by {run_config['search']['validation']}: {chosen['epochs']} epoch(s), threshold {chosen['threshold']}.")
    print(
        f"Validation split ({run_config['selection']['passages']} passages, used to choose epochs and threshold, not a held-out result): "
        f"P={chosen['cv_precision']:.3f} R={chosen['cv_recall']:.3f} F1={chosen['cv_f1']:.3f}"
    )
    print(f"Saved to {b2_distilbert.MODEL_DIR}. Manifest hash: {manifest['manifest_hash']}")
    print("Next: .venv/bin/python -m engireq.b2 predict")
    return 0


def predict_command(device: str) -> int:
    """Score documents B2 was not trained on and store the scores; returns the exit code."""
    if _no_database():
        return 1
    try:
        from .methods import b2_train
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 1
    data = store.all_for_evaluation(None, readonly=True)
    real = {d["id"] for d in data["documents"] if config.DEMO or not d["synthetic"]}
    try:
        stored = b2_train.predict([p for p in data["passages"] if p["document_id"] in real], b2_train.resolve_device(device))
    except (RuntimeError, b2_distilbert.ModelIntegrityError) as error:
        print(f"No predictions. {error}", file=sys.stderr)
        return 1
    print(f"Stored {len(stored['scores'])} B2 scores for documents B2 was not trained on (manifest {stored['manifest_hash'][:16]}).")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="python -m engireq.b2", description="Train, predict with or evaluate B2 (DistilBERT).")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="fine-tune on train, choose epochs and threshold on validation, save with a manifest")
    train.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    train.add_argument("--allow-download", action="store_true", help="allow downloading the pretrained weights (about 270 MB)")
    train.add_argument("--max-epochs", type=int, choices=range(1, 11), metavar="1-10")
    predict = sub.add_parser("predict", help="score documents B2 was not trained on and store the scores")
    predict.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    evaluate = sub.add_parser("evaluate", help="report B0 and the trained learned detectors per split")
    evaluate.add_argument("--split", choices=["train", "validation", "test", "unassigned", "all"], default="all")
    evaluate.add_argument("--json", type=Path, help="also write the full results to this file")
    args = parser.parse_args(argv)
    if args.command == "train":
        return train_command(args.device, args.allow_download, args.max_epochs)
    if args.command == "predict":
        return predict_command(args.device)
    return print_report(args.split, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
