"""B1 command line: train and evaluate the TF-IDF + logistic regression detector. CPU only.

Usage, from backend/:

    .venv/bin/python -m engireq.b1 train
    .venv/bin/python -m engireq.b1 evaluate [--split train|validation|test|unassigned|all] [--json results.json]

Both commands open the database read-only. ``train`` fits on real train labels, chooses settings on validation, and writes the model files
to data/models/b1/. ``evaluate`` reports B0 and B1 on identical passages per split, from stored gold labels only.
Either command stops, and reports nothing, when there are too few real gold labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from . import store
from .methods import b1_tfidf
from .methods.dataset import training_set, validation_set
from .report import print_report


def train_command() -> int:
    """Train B1 from the database and save it; returns the process exit code."""
    if not store.DB_PATH.is_file():
        print(f"No database at {store.DB_PATH}.", file=sys.stderr)
        return 1
    try:
        model, run_config, oof = b1_tfidf.train(training_set(), validation_set())
    except ValueError as error:
        print(f"B1 was not trained. {error}", file=sys.stderr)
        return 1
    manifest = b1_tfidf.save(model, run_config, oof)
    chosen, training = run_config["chosen"], run_config["training"]
    print(
        f"{run_config['method']} trained on {training['passages']} passages from {len(training['documents'])} train documents "
        f"({training['label_counts']['requirement']} requirement, {training['label_counts']['non_requirement']} not)."
    )
    print(f"Chosen by {run_config['search']['validation']}: features={chosen['features']}, C={chosen['C']}, threshold={chosen['threshold']}.")
    print(
        f"Validation split ({run_config['selection']['passages']} passages, used to choose the settings, not a held-out result): "
        f"P={chosen['cv_precision']:.3f} R={chosen['cv_recall']:.3f} F1={chosen['cv_f1']:.3f}"
    )
    print(f"Saved to {b1_tfidf.MODEL_DIR}. Manifest hash: {manifest['manifest_hash']}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="python -m engireq.b1", description="Train or evaluate B1 (CPU only).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="fit on train, choose settings on validation, save the model with its manifest")
    evaluate = sub.add_parser("evaluate", help="report B0 and the trained learned detectors per split from stored gold labels")
    evaluate.add_argument("--split", choices=["train", "validation", "test", "unassigned", "all"], default="all")
    evaluate.add_argument("--json", type=Path, help="also write the full results to this file")
    args = parser.parse_args(argv)
    if args.command == "train":
        return train_command()
    return print_report(args.split, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
