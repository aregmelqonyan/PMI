"""Plain-text report of B0 and the learned detectors per split, for the B1 and B2 command lines.

Reads the database read-only. Prints nothing for a split with too few real gold labels except the reason.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from . import config, store

SPLIT_NAMES = {"train": "Train", "validation": "Validation", "test": "Held-out test", "unassigned": "Unassigned"}
METHOD_NAMES = {"b0": "B0 rules", "b1": "B1 TF-IDF+LR", "b2": "B2 DistilBERT"}
ROWS = [
    ("Detection F1", "detection", "f1"),
    ("Precision", "detection", "precision"),
    ("Recall", "detection", "recall"),
    ("Macro-F1", "detection", "macro_f1"),
    ("Constraint exact-match F1", "constraints", "f1"),
    ("Source-link accuracy", "source_link", "accuracy"),
    ("Unsupported-output rate", "unsupported", "rate"),
]
MISSING = {"no_labels": "no labels yet", "no_gold": "no gold yet", "no_records": "no records"}


def _value(metric: Optional[dict[str, Any]]) -> str:
    if not metric or metric["value"] is None:
        return "—"
    ci = metric["ci95"]
    return f"{metric['value']:.3f} [{ci[0]:.3f}–{ci[1]:.3f}]" if ci else f"{metric['value']:.3f} [CI: 2+ docs]"


def _cell(split_metrics: dict[str, Any], group: str, name: str) -> str:
    part = split_metrics[group]
    return MISSING[part["status"]] if part["status"] != "ok" else _value(part["metrics"][name])


def print_report(split: str, json_path: Optional[Path]) -> int:
    """Print B0 and the learned detectors per split; returns the process exit code."""
    from .evaluate import learned_comparison

    if not store.DB_PATH.is_file():
        print(f"No database at {store.DB_PATH}.", file=sys.stderr)
        return 1
    data = store.all_for_evaluation(None, readonly=True)
    result = learned_comparison(data, {d["id"]: d["filename"] for d in data["documents"]})
    for name, status in result["methods"].items():
        if status["status"] == "ok":
            model = status["model"]
            settings = ", ".join(f"{k}={v}" for k, v in model["settings"].items())
            print(f"{METHOD_NAMES[name]}: {model['method']} · manifest {model['manifest_hash'][:16]} · {settings}")
        else:
            print(f"{METHOD_NAMES[name]}: {status['reason']}")
    if result["status"] != "ok":
        return 1
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    if config.DEMO:
        print(config.DEMO_LABEL)
    scope = "All demo documents" if config.DEMO else "Real (non-synthetic) documents only"
    print(f"{scope}. Intervals: 95%, document bootstrap. Span IoU threshold {result['span_iou_threshold']}.")

    reported = 0
    for key in list(SPLIT_NAMES) if split == "all" else [split]:
        part = result["partitions"][key]
        print(f"\n== {SPLIT_NAMES[key]} ==")
        if part["status"] != "ok":
            print(f"Not reported. {part['reason']} ({part['labels']['requirement']} requirement / {part['labels']['non_requirement']} not labeled)")
            continue
        reported += 1
        columns = ["b0"] + part["methods"]
        print(
            f"{part['passages']} passages in {part['documents']} documents, identical for every method "
            f"({part['labels']['requirement']} requirement / {part['labels']['non_requirement']} not labeled)."
        )
        if key == "validation":
            print("Validation chose each model's settings, so these scores are optimistic and not evidence.")
        print(f"{'Metric':<28}" + "".join(f"{METHOD_NAMES[c]:<30}" for c in columns))
        for label, group, name in ROWS:
            print(f"{label:<28}" + "".join(f"{_cell(part['metrics'][c], group, name):<30}" for c in columns))
        print("Calibration of predicted probabilities (reported separately):")
        for name in part["methods"]:
            cal = part["calibration"][name]
            if cal["status"] != "ok":
                print(f"  {METHOD_NAMES[name]}: no labels yet")
                continue
            print(f"  {METHOD_NAMES[name]}: ECE {_value(cal['ece'])}, Brier {_value(cal['brier'])}, n={cal['n']}, {cal['bins']} equal-width bins")
            for row in cal["reliability"]:
                if row["count"]:
                    print(
                        f"    [{row['low']:.1f}, {row['high']:.1f}) n={row['count']:<5} "
                        f"mean score {row['mean_score']:.3f}  requirement rate {row['requirement_rate']:.3f}"
                    )
    if json_path:
        json_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"\nFull results written to {json_path}")
    return 0 if reported else 1
