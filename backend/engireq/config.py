"""Evaluation settings, fixed before any results are looked at.

Each value can be overridden with an environment variable, so the settings used for a reported run are explicit.
"""

from __future__ import annotations

import os


def _float(name: str, default: float, low: float, high: float) -> float:
    value = float(os.environ.get(name, default))
    if not low < value <= high:
        raise ValueError(f"{name} must be in ({low}, {high}], got {value}.")
    return value


# A predicted record is correctly linked to a gold requirement when the character-span IoU is at least this value.
SPAN_IOU_THRESHOLD = _float("ENGIREQ_SPAN_IOU_THRESHOLD", 0.5, 0.0, 1.0)
# Document-cluster bootstrap: whole documents are resampled with replacement.
BOOTSTRAP_RESAMPLES = int(os.environ.get("ENGIREQ_BOOTSTRAP_RESAMPLES", 2000))
BOOTSTRAP_SEED = int(os.environ.get("ENGIREQ_BOOTSTRAP_SEED", 20261215))

# Learned detectors are not trained, and learned results are not reported, below these amounts of real gold labels.
B1_MIN_TRAIN_DOCUMENTS = int(os.environ.get("ENGIREQ_MIN_TRAIN_DOCUMENTS", 2))
B1_MIN_LABELS_PER_CLASS = int(os.environ.get("ENGIREQ_MIN_LABELS_PER_CLASS", 10))
B1_MIN_VALIDATION_LABELS_PER_CLASS = int(os.environ.get("ENGIREQ_MIN_VALIDATION_LABELS_PER_CLASS", 3))

# Source-safe splitting: whole documents, seeded, duplicates kept together.
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_SEED = int(os.environ.get("ENGIREQ_SPLIT_SEED", 20261215))
NEAR_DUPLICATE_JACCARD = _float("ENGIREQ_NEAR_DUPLICATE_JACCARD", 0.8, 0.0, 1.0)
MINHASH_PERMUTATIONS = 128
SHINGLE_WORDS = 5

# --- deployment and limits (environment variables, referenced by name only) ---------------------
MAX_UPLOAD_MB = int(os.environ.get("ENGIREQ_MAX_UPLOAD_MB", 60))
MAX_RESTORE_MB = int(os.environ.get("ENGIREQ_MAX_RESTORE_MB", 500))
UPLOADS_PER_MINUTE = int(os.environ.get("ENGIREQ_UPLOADS_PER_MINUTE", 10))
AI_RUNS_PER_MINUTE = int(os.environ.get("ENGIREQ_AI_RUNS_PER_MINUTE", 5))
REQUESTS_PER_MINUTE = int(os.environ.get("ENGIREQ_REQUESTS_PER_MINUTE", 600))
# Behind a reverse proxy (Render), the client address is the first X-Forwarded-For entry.
TRUST_PROXY = os.environ.get("ENGIREQ_TRUST_PROXY", "false").lower() == "true"
LOG_LEVEL = os.environ.get("ENGIREQ_LOG_LEVEL", "INFO").upper()


def storage_mode() -> str:
    """ "persistent" or "ephemeral" (data lost on restart). Render's free plan has no persistent disk."""
    mode = os.environ.get("ENGIREQ_STORAGE", "").lower()
    if mode in ("persistent", "ephemeral"):
        return mode
    return "ephemeral" if os.environ.get("RENDER") else "persistent"


# --- demo mode -----------------------------------------------------------------------------------
# A generated, fully synthetic demo corpus (backend/demo/build_demo.py) may be split and used for training only in
# demo mode, and demo mode refuses to run on the real data folder. Everything it shows is labelled as demo data.
DEMO = os.environ.get("ENGIREQ_DEMO", "").lower() in ("1", "true", "yes")
DEMO_LABEL = "DEMO: synthetic data generated for demonstration; numbers show the software working, not research results"


def check_demo_data_dir(data_dir: os.PathLike[str], default_dir: os.PathLike[str]) -> None:
    """Refuse demo mode on the real data folder, so demo and research data can never mix."""
    from pathlib import Path

    if DEMO and Path(data_dir).resolve() == Path(default_dir).resolve():
        raise RuntimeError("ENGIREQ_DEMO is set but ENGIREQ_DATA_DIR is the real data folder. Use ./run-demo.sh (backend/demo-data).")
