"""Metrics computed only from stored human labels and decisions (proposal section 4.8)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Optional
from collections.abc import Callable

from . import config, methods, store
from .methods import b1_tfidf, b2_distilbert
from .methods.base import ModelIntegrityError
from .methods.dataset import too_few_labels
from .metrics import (
    CALIBRATION_BINS,
    add_counts,
    bootstrap_ci,
    brier,
    calibration_counts,
    cohen_kappa,
    ece,
    kappa_counts,
    link_counts,
    macro_f1,
    match_constraints,
    observed_agreement,
    prf,
    reliability,
    span_agreement,
    span_agreement_counts,
)
from .metrics import safe as _safe
from .pipeline import analyze_text
from .validate import FULL, OFF, ValidatorConfig, count_assertions, validate_record

REGRESSION_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "regression.json"
EDITABLE_FIELDS = ["requirement_type", "component", "action_or_state", "condition", "exception", "negated", "constraints"]
PARTITIONS = ("train", "validation", "test", "unassigned")
_STAT: dict[str, Callable[[dict[str, int]], Optional[float]]] = {
    "precision": lambda c: prf(c["tp"], c["fp"], c["fn"])["precision"],
    "recall": lambda c: prf(c["tp"], c["fp"], c["fn"])["recall"],
    "f1": lambda c: prf(c["tp"], c["fp"], c["fn"])["f1"],
}


def _bootstrap_f1(per_document: list[dict[str, int]]) -> Optional[list[float]]:
    """95% percentile interval, resampling whole documents so passages in one document stay together."""
    return bootstrap_ci(per_document, _STAT["f1"])


def _detection(passages: list[dict], names: dict[str, str], predict: Callable[[dict], bool], keep_errors: bool = True) -> dict[str, Any]:
    per: dict[str, dict[str, int]] = {}
    errors: list[dict] = []
    uncertain = 0
    for passage in passages:
        label = passage["gold_label"]
        if label is None:
            continue
        if label == "uncertain":
            uncertain += 1
            continue
        row = per.setdefault(passage["document_id"], {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        gold, predicted = label == "requirement", predict(passage)
        key = "tp" if gold and predicted else "fn" if gold else "fp" if predicted else "tn"
        row[key] += 1
        if keep_errors and key in ("fp", "fn"):
            errors.append(
                {
                    "kind": key,
                    "document_id": passage["document_id"],
                    "filename": names.get(passage["document_id"]),
                    "span_id": passage["span_id"],
                    "page": passage.get("page"),
                    "text": passage["text"],
                    "reason": passage["reason"],
                }
            )

    total = {k: sum(row[k] for row in per.values()) for k in ("tp", "fp", "fn", "tn")}
    positive = prf(total["tp"], total["fp"], total["fn"])
    negative = prf(total["tn"], total["fn"], total["fp"])
    macro = None
    if positive["f1"] is not None and negative["f1"] is not None:
        macro = (positive["f1"] + negative["f1"]) / 2
    documents = [
        {"document_id": doc_id, "filename": names.get(doc_id), "labeled": sum(row.values()), **row, **prf(row["tp"], row["fp"], row["fn"])}
        for doc_id, row in per.items()
    ]
    documents.sort(key=lambda d: d["filename"] or "")
    return {
        "confusion": total,
        **positive,
        "macro_f1": macro,
        "f1_ci95": _bootstrap_f1(list(per.values())),
        "labeled": sum(total.values()),
        "uncertain_excluded": uncertain,
        "documents": documents,
        "errors": errors[:200],
    }


def _review(records: list[dict], audit: list[dict]) -> dict[str, Any]:
    status_counts = {s: sum(r["review_status"] == s for r in records) for s in ("unreviewed", "accepted", "edited", "rejected")}
    reviewed = [r for r in records if r["review_status"] != "unreviewed"]
    timed = [r["elapsed_ms"] for r in reviewed if r["review_status"] != "rejected" and r["elapsed_ms"] > 0]

    outcomes = {o: {"total": 0, "accepted": 0, "edited": 0, "rejected": 0, "unreviewed": 0} for o in ("pass", "warn", "abstain")}
    for record in records:
        row = outcomes[record["original_overall"]]
        row["total"] += 1
        row[record["review_status"]] += 1

    field_edits = {f: 0 for f in EDITABLE_FIELDS}
    for event in audit:
        if event["action"] != "edit" or event["before"] is None or event["after"] is None:
            continue
        before, after = json.loads(event["before"]), json.loads(event["after"])
        for name in EDITABLE_FIELDS:
            if before.get(name) != after.get(name):
                field_edits[name] += 1

    kept = status_counts["accepted"] + status_counts["edited"]
    return {
        "total_records": len(records),
        "status": status_counts,
        "reviewed": len(reviewed),
        "accepted_unchanged_rate": _safe(status_counts["accepted"], len(reviewed)),
        "kept_rate": _safe(kept, len(reviewed)),
        "median_ms_per_kept_record": statistics.median(timed) if timed else None,
        "validator_outcomes": outcomes,
        "field_edits": field_edits,
    }


# --- metrics by split (train / validation / test / unassigned) -----------------------------------


def _with_ci(
    per_document: list[dict[str, int]], total: dict[str, int], statistics_: dict[str, Callable[[dict[str, int]], Optional[float]]]
) -> dict[str, dict[str, Any]]:
    return {name: {"value": fn(total), "ci95": bootstrap_ci(per_document, fn)} for name, fn in statistics_.items()}


_LINK_STAT = {"accuracy": lambda c: _safe(c["linked"], c["gold"]), "precision": lambda c: _safe(c["linked"], c["predicted"])}
_UNSUPPORTED_STAT = {"rate": lambda c: _safe(c["unsupported"], c["assertions"])}


def _span(record: dict) -> tuple[str, int, int]:
    """A record's evidence span; offsets that are not integers (possible in model output) give an empty span."""
    evidence = record["evidence"]
    start, end = evidence.get("start_char"), evidence.get("end_char")
    if isinstance(start, int) and isinstance(end, int) and not isinstance(start, bool) and not isinstance(end, bool):
        return evidence["block_id"], start, end
    return evidence["block_id"], 0, 0


def split_metrics(
    document_ids: list[str],
    passages: list[dict],
    predicted_records: list[dict],
    gold: list[dict],
    blocks: dict[tuple[str, str], str],
    names: dict[str, str],
    threshold: float,
) -> dict[str, Any]:
    """All quality metrics for one set of documents, from stored gold labels and stored (original) predictions.

    ``predicted_records`` are the method's original records, before any human review. A metric whose gold data is
    missing has status "no_labels" / "no_gold" / "no_records" and no value, never a placeholder number.
    """
    # Detection: one decision per labeled passage; "uncertain" is left out.
    detection_rows: dict[str, dict[str, int]] = {}
    uncertain = 0
    for p in passages:
        label = p["gold_label"]
        if label is None:
            continue
        if label == "uncertain":
            uncertain += 1
            continue
        row = detection_rows.setdefault(p["document_id"], {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        gold_positive, predicted = label == "requirement", bool(p["detected"])
        row["tp" if gold_positive and predicted else "fn" if gold_positive else "fp" if predicted else "tn"] += 1
    detection_total = add_counts(detection_rows.values(), ("tp", "fp", "fn", "tn"))
    labeled = sum(detection_total.values())

    # Constraints and source links: only passages labeled "requirement" that have gold requirement annotations.
    requirement_spans = {p["span_id"] for p in passages if p["gold_label"] == "requirement"}
    gold_in = [g for g in gold if g["span_id"] in requirement_spans]
    gold_spans = {g["span_id"] for g in gold_in}
    predicted_in = [r for r in predicted_records if r["span_id"] in gold_spans]
    constraint_rows: dict[str, dict[str, int]] = {}
    for span in sorted(gold_spans):
        span_gold = [g for g in gold_in if g["span_id"] == span]
        span_predicted = [r for r in predicted_in if r["span_id"] == span]
        counts = match_constraints([c for g in span_gold for c in g["constraints"]], [c for r in span_predicted for c in r["constraints"]])
        row = constraint_rows.setdefault(span_gold[0]["document_id"], {"tp": 0, "fp": 0, "fn": 0, "reversed_operator": 0})
        for key, value in counts.items():
            row[key] += value
    link_rows: dict[str, dict[str, int]] = {}
    for doc_id in sorted({g["document_id"] for g in gold_in}):  # block ids repeat across documents, so match per document
        link_rows[doc_id] = link_counts(
            [(g["block_id"], g["start_char"], g["end_char"]) for g in gold_in if g["document_id"] == doc_id],
            [_span(r) for r in predicted_in if r["document_id"] == doc_id],
            threshold,
        )
    constraint_total = add_counts(constraint_rows.values(), ("tp", "fp", "fn", "reversed_operator"))
    link_total = add_counts(link_rows.values(), ("linked", "gold", "predicted"))

    # Unsupported output: every predicted field value checked against the source, for all records in these documents.
    unsupported_rows: dict[str, dict[str, int]] = {}
    for record in predicted_records:
        assertions, bad = count_assertions(record, blocks.get((record["document_id"], record["evidence"]["block_id"])))
        row = unsupported_rows.setdefault(record["document_id"], {"assertions": 0, "unsupported": 0})
        row["assertions"] += assertions
        row["unsupported"] += bad
    unsupported_total = add_counts(unsupported_rows.values(), ("assertions", "unsupported"))

    documents = []
    for doc_id in sorted(document_ids, key=lambda d: names.get(d) or ""):
        det = detection_rows.get(doc_id)
        con = constraint_rows.get(doc_id)
        link = link_rows.get(doc_id)
        uns = unsupported_rows.get(doc_id)
        documents.append(
            {
                "document_id": doc_id,
                "filename": names.get(doc_id),
                "labeled": sum(det.values()) if det else 0,
                "detection": {**prf(det["tp"], det["fp"], det["fn"]), "macro_f1": macro_f1(det)} if det else None,
                "gold_requirements": link["gold"] if link else 0,
                "constraints": prf(con["tp"], con["fp"], con["fn"]) if con else None,
                "source_link_accuracy": _LINK_STAT["accuracy"](link) if link else None,
                "unsupported_rate": _UNSUPPORTED_STAT["rate"](uns) if uns else None,
            }
        )

    return {
        "documents": len(document_ids),
        "detection": {
            "status": "ok" if labeled else "no_labels",
            "labeled": labeled,
            "uncertain_excluded": uncertain,
            "documents_labeled": len(detection_rows),
            "confusion": detection_total,
            "metrics": _with_ci(list(detection_rows.values()), detection_total, {**_STAT, "macro_f1": macro_f1}) if labeled else None,
        },
        "constraints": {
            "status": "ok" if gold_in else "no_gold",
            "gold_requirements": len(gold_in),
            "passages_in_scope": len(gold_spans),
            "requirement_passages_without_gold": len(requirement_spans - gold_spans),
            "counts": constraint_total,
            "metrics": _with_ci(list(constraint_rows.values()), constraint_total, _STAT) if gold_in else None,
        },
        "source_link": {
            "status": "ok" if gold_in else "no_gold",
            "threshold": threshold,
            "counts": link_total,
            "metrics": _with_ci(list(link_rows.values()), link_total, _LINK_STAT) if gold_in else None,
        },
        "unsupported": {
            "status": "ok" if predicted_records else "no_records",
            "records": len(predicted_records),
            "counts": unsupported_total,
            "metrics": _with_ci(list(unsupported_rows.values()), unsupported_total, _UNSUPPORTED_STAT) if predicted_records else None,
        },
        "by_document": documents,
    }


def evaluation_by_partition(data: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """Rules B0 measured separately on train, validation, test and unassigned documents."""
    partition_of = {d["id"]: d["partition"] for d in data["documents"]}
    originals = [{**r["original"], "document_id": r["document_id"]} for r in data["records"] if r["method"] == "b0"]
    result: dict[str, Any] = {
        "method": "b0",
        "span_iou_threshold": config.SPAN_IOU_THRESHOLD,
        "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
        "partitions": {},
    }
    for part in PARTITIONS:
        docs = {d for d, p in partition_of.items() if p == part}
        result["partitions"][part] = split_metrics(
            sorted(docs),
            [p for p in data["passages"] if p["document_id"] in docs],
            [r for r in originals if r["document_id"] in docs],
            [g for g in data["gold"] if g["document_id"] in docs],
            data["blocks"],
            names,
            config.SPAN_IOU_THRESHOLD,
        )
    return result


LEARNED = {"b1": "B1", "b2": "B2"}


def _load_learned() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Every trained learned detector, and a status line for each one (trained, not trained, or failing its manifest)."""
    loaders = {"b1": b1_tfidf.load, "b2": b2_distilbert.load}
    loaded: dict[str, Any] = {}
    status: dict[str, dict[str, Any]] = {}
    for name, loader in loaders.items():
        try:
            model = loader()
        except ModelIntegrityError as error:
            status[name] = {"status": "integrity_error", "reason": str(error)}
            continue
        if model is None:
            status[name] = {
                "status": "not_trained",
                "reason": f"{LEARNED[name]} has not been trained. Run from backend/: .venv/bin/python -m engireq.{name} train",
            }
            continue
        loaded[name] = model
        status[name] = {"status": "ok", "model": model.summary()}
    return loaded, status


def _calibration(scope: list[dict], decisions: dict[str, Any]) -> dict[str, Any]:
    """Reliability table, ECE and Brier score of a detector's probabilities on the labeled passages in scope."""
    per_document: dict[str, dict[str, float]] = {}
    for doc_id in sorted({p["document_id"] for p in scope}):
        rows = [p for p in scope if p["document_id"] == doc_id and p["gold_label"] in ("requirement", "non_requirement")]
        if rows:
            per_document[doc_id] = calibration_counts([decisions[p["span_id"]].score for p in rows], [p["gold_label"] == "requirement" for p in rows])
    if not per_document:
        return {"status": "no_labels", "n": 0}
    keys = sorted({k for row in per_document.values() for k in row})
    total = add_counts(per_document.values(), keys)
    rows = list(per_document.values())
    return {
        "status": "ok",
        "n": int(total["n"]),
        "bins": CALIBRATION_BINS,
        "ece": {"value": ece(total), "ci95": bootstrap_ci(rows, ece)},
        "brier": {"value": brier(total), "ci95": bootstrap_ci(rows, brier)},
        "reliability": reliability(total),
    }


def learned_comparison(data: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """B0 and every trained learned detector (B1, B2) per split, on identical passages, with the same metric code.

    Real (non-synthetic) documents only. Within a split, the scope is the passages that every included detector can
    score without leakage (see ``base.decide_without_leakage``); a detector with no scores in a split is left out of
    that split rather than shrinking it. A split with too few real gold labels reports its counts and no metric values.
    Calibration of each detector's probabilities is reported separately from detection quality.
    """
    loaded, status = _load_learned()
    if not loaded:
        return {"status": "none_trained", "methods": status, "partitions": {}}

    partition_of = {d["id"]: d["partition"] for d in data["documents"]}
    sha_of = {d["id"]: d["sha256"] for d in data["documents"]}
    synthetic = _excluded_synthetic(data)
    real_passages = [p for p in data["passages"] if p["document_id"] not in synthetic]
    b0_originals: dict[str, list[dict]] = {}
    for r in data["records"]:
        if r["method"] == "b0":
            b0_originals.setdefault(r["original"]["span_id"], []).append(r["original"])
    labeled_now = {p["span_id"]: p["gold_label"] == "requirement" for p in real_passages if p["gold_label"] in ("requirement", "non_requirement")}

    decisions: dict[str, dict[str, Any]] = {}
    skipped: dict[str, dict[str, int]] = {}
    warnings: list[str] = []
    for name, model in loaded.items():
        decisions[name], skipped[name] = model.decide(real_passages, partition_of)
        label = LEARNED[name]
        if skipped[name]["test_document_in_training"]:
            warnings.append(f"Some test documents were used to fit or tune {label}. They are left out; retrain {label}.")
        # Labels changed since training, plus labels added to training documents after training.
        drift = sum(1 for span, label_then in model.training_labels.items() if span in labeled_now and labeled_now[span] != label_then)
        drift += sum(
            1
            for p in real_passages
            if p["document_id"] in model.training_documents and p["span_id"] in labeled_now and p["span_id"] not in model.training_labels
        )
        if drift:
            warnings.append(f"{drift} train label(s) changed or were added after {label} was trained. Retrain {label} to include them.")
        if skipped[name]["not_scored"]:
            warnings.append(f"{skipped[name]['not_scored']} passages have no current {label} score. Run: .venv/bin/python -m engireq.{name} predict")

    partitions: dict[str, Any] = {}
    for part in PARTITIONS:
        docs = {d for d, p in partition_of.items() if p == part and d not in synthetic}
        in_split = [p for p in real_passages if p["document_id"] in docs]
        included = [n for n in loaded if any(p["span_id"] in decisions[n] for p in in_split)]
        scope = [p for p in in_split if included and all(p["span_id"] in decisions[n] for n in included)]
        requirement = sum(p["gold_label"] == "requirement" for p in scope)
        non_requirement = sum(p["gold_label"] == "non_requirement" for p in scope)
        entry: dict[str, Any] = {
            "methods": included,
            "passages": len(scope),
            "documents": len({p["document_id"] for p in scope}),
            "labels": {"requirement": requirement, "non_requirement": non_requirement},
            "prediction_sources": {
                n: {s: sum(decisions[n][p["span_id"]].source == s for p in scope) for s in {decisions[n][p["span_id"]].source for p in scope}}
                for n in included
            },
        }
        if not included:
            partitions[part] = {**entry, "status": "no_predictions", "reason": "No learned detector has scores for this split."}
            continue
        problem = too_few_labels(requirement, non_requirement)
        if problem:
            partitions[part] = {**entry, "status": "too_few_labels", "reason": problem}
            continue
        spans = {p["span_id"] for p in scope}
        doc_ids = sorted({p["document_id"] for p in scope})
        gold = [g for g in data["gold"] if g["span_id"] in spans]
        threshold = config.SPAN_IOU_THRESHOLD
        metrics = {"b0": split_metrics(doc_ids, scope, [r for s in spans for r in b0_originals.get(s, [])], gold, data["blocks"], names, threshold)}
        calibration: dict[str, Any] = {}
        for name in included:
            records = []
            for p in scope:
                decision = decisions[name][p["span_id"]]
                if decision.is_requirement:
                    records += [
                        item["record"]
                        for item in methods.detector_records(
                            loaded[name].config["method"],
                            name,
                            p,
                            decision,
                            data["blocks"][(p["document_id"], p["block_id"])],
                            sha_of[p["document_id"]],
                            b0_originals.get(p["span_id"], []),
                        )
                    ]
            detected = [{**p, "detected": decisions[name][p["span_id"]].is_requirement} for p in scope]
            metrics[name] = split_metrics(doc_ids, detected, records, gold, data["blocks"], names, threshold)
            calibration[name] = _calibration(scope, decisions[name])
        partitions[part] = {**entry, "status": "ok", "metrics": metrics, "calibration": calibration}

    return {
        "status": "ok",
        "methods": status,
        "excluded": skipped,
        "warnings": warnings,
        "span_iou_threshold": config.SPAN_IOU_THRESHOLD,
        "partitions": partitions,
    }


# --- B3 / B4 and their ablations -------------------------------------------------------------------

LLM_VARIANTS: list[dict[str, Any]] = [
    {"key": "b3", "label": "B3 LLM, constrained output", "gate": False, "constrained": True, "context": True, "checks": FULL, "deliver": "all"},
    {
        "key": "b3-free",
        "label": "B3 LLM, unconstrained output",
        "gate": False,
        "constrained": False,
        "context": True,
        "checks": FULL,
        "deliver": "all",
    },
    {"key": "b4", "label": "B4 hybrid", "gate": True, "constrained": True, "context": True, "checks": FULL, "deliver": "checked"},
    {"key": "b4-noval", "label": "B4 without validation", "gate": True, "constrained": True, "context": True, "checks": OFF, "deliver": "checked"},
    {
        "key": "b4-nospan",
        "label": "B4 without exact-span check",
        "gate": True,
        "constrained": True,
        "context": True,
        "checks": ValidatorConfig(span=False),
        "deliver": "checked",
    },
    {
        "key": "b4-noctx",
        "label": "B4 without context window",
        "gate": True,
        "constrained": True,
        "context": False,
        "checks": FULL,
        "deliver": "checked",
    },
]


def _matches(run: dict[str, Any], variant: dict[str, Any]) -> bool:
    config = run["config"].get("config", {})
    gated = config.get("gate", "none") != "none"
    return (
        bool(config)
        and gated == variant["gate"]
        and config.get("constrained") == variant["constrained"]
        and config.get("context") == variant["context"]
    )


def _variant_output(variant: dict[str, Any], data: dict[str, Any], real_documents: set[str]) -> dict[str, dict[str, Any]]:
    """Per passage: prediction, delivered records and call facts, from the latest matching run of each document.

    Delivered records: everything for B3 and for B4 without validation; for B4, the records the validator does not
    send to the expert (abstain). The unsupported-output rate is always measured by the same metric code.
    """
    from . import llm

    latest: dict[str, dict[str, Any]] = {}
    for run in data["llm_runs"]:
        if run["document_id"] in real_documents and _matches(run, variant):
            latest[run["document_id"]] = run  # runs are ordered by id, so the last one wins
    calls_by_run: dict[int, dict[str, dict[str, Any]]] = {}
    for call in data["llm_calls"]:
        calls_by_run.setdefault(call["run_id"], {})[call["span_id"]] = call
    sha_of = {d["id"]: d["sha256"] for d in data["documents"]}
    passages_of: dict[str, list[dict]] = {}
    for p in data["passages"]:
        passages_of.setdefault(p["document_id"], []).append(p)

    out: dict[str, dict[str, Any]] = {}
    for doc_id, run in latest.items():
        settings = run["config"]
        unscored = set(settings.get("gate", {}).get("unscored_spans", []))
        calls = calls_by_run.get(run["id"], {})
        config = llm.RunConfig(**settings["config"])
        for p in llm.scope(passages_of.get(doc_id, []), run["page_from"], run["page_to"]):
            if p["span_id"] in unscored:
                continue
            call = calls.get(p["span_id"])
            entry: dict[str, Any] = {
                "run_id": run["id"],
                "fewshot": set(settings.get("fewshot_spans", [])),
                "call": call,
                "status": "gated_out" if call is None and variant["gate"] else (call["status"] if call else "missing"),
                "predicted": False,
                "records": [],
                "all_records": [],
            }
            if call is not None and call["status"] == "ok":
                answer, _ = llm.parse_answer(call["response"] or "")
                if answer is not None and answer.get("is_requirement") is True:
                    entry["predicted"] = True
                    block = data["blocks"][(doc_id, p["block_id"])]
                    trace = [f"model:{call['model']}", f"prompt:{call['prompt_version']}", f"run:{config.key()}"]
                    built = llm.build_records(p, block, answer, doc_id, sha_of[doc_id], f"{variant['label']}:{call['model']}", trace)
                    checked = [(r, validate_record(r, block, variant["checks"])) for r in built]
                    entry["all_records"] = checked
                    entry["records"] = [r for r, v in checked if variant["deliver"] == "all" or v["overall"] != "abstain"]
            out[p["span_id"]] = entry
    return out


def llm_comparison(data: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """B3, B4 and the ablations per split, with B0 on identical passages. Real documents only.

    Scope: passages every included variant covers, minus every few-shot example passage. A variant with no run in a
    split is left out of that split. Splits with too few real gold labels report counts only.
    """
    real_documents = {d["id"] for d in data["documents"]} - _excluded_synthetic(data)
    outputs = {v["key"]: _variant_output(v, data, real_documents) for v in LLM_VARIANTS}
    available = [v for v in LLM_VARIANTS if outputs[v["key"]]]
    if not available:
        return {
            "status": "no_runs",
            "variants": [],
            "partitions": {},
            "reason": "No finished AI runs on real documents. Run B3 or B4 on a document marked for external use.",
        }
    partition_of = {d["id"]: d["partition"] for d in data["documents"]}
    b0_originals: dict[str, list[dict]] = {}
    for r in data["records"]:
        if r["method"] == "b0":
            b0_originals.setdefault(r["original"]["span_id"], []).append(r["original"])

    partitions: dict[str, Any] = {}
    for part in PARTITIONS:
        in_split = [p for p in data["passages"] if p["document_id"] in real_documents and partition_of[p["document_id"]] == part]
        included = [v for v in available if any(p["span_id"] in outputs[v["key"]] for p in in_split)]
        fewshot = set().union(*[e["fewshot"] for v in included for e in outputs[v["key"]].values()]) if included else set()
        scope = [p for p in in_split if included and p["span_id"] not in fewshot and all(p["span_id"] in outputs[v["key"]] for v in included)]
        requirement = sum(p["gold_label"] == "requirement" for p in scope)
        non_requirement = sum(p["gold_label"] == "non_requirement" for p in scope)
        entry: dict[str, Any] = {
            "variants": [v["key"] for v in included],
            "passages": len(scope),
            "documents": len({p["document_id"] for p in scope}),
            "fewshot_excluded": len(fewshot & {p["span_id"] for p in in_split}),
            "labels": {"requirement": requirement, "non_requirement": non_requirement},
        }
        if not included:
            partitions[part] = {**entry, "status": "no_runs", "reason": "No AI run covers this split."}
            continue
        problem = too_few_labels(requirement, non_requirement)
        if problem:
            partitions[part] = {**entry, "status": "too_few_labels", "reason": problem}
            continue
        spans = {p["span_id"] for p in scope}
        doc_ids = sorted({p["document_id"] for p in scope})
        gold = [g for g in data["gold"] if g["span_id"] in spans]
        threshold = config.SPAN_IOU_THRESHOLD
        metrics = {"b0": split_metrics(doc_ids, scope, [r for s in spans for r in b0_originals.get(s, [])], gold, data["blocks"], names, threshold)}
        facts: dict[str, Any] = {}
        for v in included:
            rows = [outputs[v["key"]][p["span_id"]] for p in scope]
            detected = [{**p, "detected": outputs[v["key"]][p["span_id"]]["predicted"]} for p in scope]
            delivered = [r for row in rows for r in row["records"]]
            metrics[v["key"]] = split_metrics(doc_ids, detected, delivered, gold, data["blocks"], names, threshold)
            produced = [r for row in rows for r, _ in row["all_records"]]
            calls = [row["call"] for row in rows if row["call"] is not None]
            facts[v["key"]] = {
                "label": v["label"],
                "validator": v["checks"].name(),
                "records": len(produced),
                "delivered": len(delivered),
                "held_for_review_rate": _safe(len(produced) - len(delivered), len(produced)),
                "calls": len(calls),
                "invalid_outputs": sum(c["status"] == "invalid_output" for c in calls),
                "failed_calls": sum(c["status"] == "error" for c in calls),
                "gated_out": sum(row["status"] == "gated_out" for row in rows),
                "quotes_misplaced": sum(any("not at the stated offsets" in t for t in r.get("trace", [])) for r in produced),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "cost_usd": sum(c["cost"] for c in calls),
                "elapsed_ms": sum(c["elapsed_ms"] for c in calls),
                "models": sorted({c["model"] for c in calls}),
                "prompt_versions": sorted({c["prompt_version"] for c in calls}),
                "shares_calls_with": "b4" if v["key"] in ("b4-noval", "b4-nospan") else None,
            }
        partitions[part] = {**entry, "status": "ok", "metrics": metrics, "facts": facts}
    return {
        "status": "ok",
        "variants": [{"key": v["key"], "label": v["label"]} for v in available],
        "span_iou_threshold": config.SPAN_IOU_THRESHOLD,
        "partitions": partitions,
    }


# --- inter-annotator agreement ------------------------------------------------------------------


def agreement(data: dict[str, Any]) -> dict[str, Any]:
    """Agreement between annotators A and B, from stored annotations only (never the final or adjudicated gold).

    Labels: Cohen's kappa over passages both annotators labeled (requirement / non_requirement / uncertain).
    Spans: on passages both labeled "requirement" and both marked requirements, one-to-one span matching at the
    configured IoU, then agreement on the fields of matched pairs. Intervals resample whole documents.
    """
    real = {d["id"] for d in data["documents"]} - _excluded_synthetic(data)
    passages = [p for p in data["passages"] if p["document_id"] in real]
    status_counts: dict[str, int] = {}
    for p in passages:
        if p.get("annotations"):
            status_counts[p["label_status"]] = status_counts.get(p["label_status"], 0) + 1
    label_rows: dict[str, list[tuple[str, str]]] = {}
    for p in passages:
        roles = p.get("annotations") or {}
        if "A" in roles and "B" in roles:
            label_rows.setdefault(p["document_id"], []).append((roles["A"]["label"], roles["B"]["label"]))
    per_doc = [kappa_counts(rows) for rows in label_rows.values()]
    total = add_counts(per_doc, per_doc[0].keys()) if per_doc else kappa_counts([])
    result: dict[str, Any] = {"label_status": status_counts, "documents_double_labeled": len(label_rows), "passages_double_labeled": total["n"]}
    if not total["n"]:
        return {**result, "status": "no_double_annotations"}
    result.update(
        status="ok",
        confusion={k: v for k, v in total.items() if k != "n"},
        kappa={"value": cohen_kappa(total), "ci95": bootstrap_ci(per_doc, cohen_kappa)},
        observed_agreement={"value": observed_agreement(total), "ci95": bootstrap_ci(per_doc, observed_agreement)},
    )

    gold_by_span: dict[str, dict[str, list[dict]]] = {}
    for g in data["gold_all"]:
        gold_by_span.setdefault(g["span_id"], {}).setdefault(g["role"], []).append(g)
    span_rows: dict[str, dict[str, float]] = {}
    missing = 0
    for p in passages:
        roles = p.get("annotations") or {}
        if roles.get("A", {}).get("label") != "requirement" or roles.get("B", {}).get("label") != "requirement":
            continue
        marked = gold_by_span.get(p["span_id"], {})
        if not marked.get("A") or not marked.get("B"):
            missing += 1
            continue
        counts = span_agreement_counts(marked["A"], marked["B"], config.SPAN_IOU_THRESHOLD)
        row = span_rows.setdefault(p["document_id"], {})
        for key, value in counts.items():
            row[key] = row.get(key, 0) + value
    if not span_rows:
        result["spans"] = {"status": "no_double_spans", "passages_missing_spans": missing}
        return result
    keys = sorted({k for row in span_rows.values() for k in row})
    rows = list(span_rows.values())
    spans = add_counts(rows, keys)
    rate = lambda key: (lambda c: _safe(c[key], c["matched"]))  # noqa: E731
    result["spans"] = {
        "status": "ok",
        "threshold": config.SPAN_IOU_THRESHOLD,
        "passages_missing_spans": missing,
        "counts": spans,
        "agreement": {"value": span_agreement(spans), "ci95": bootstrap_ci(rows, span_agreement)},
        "mean_iou": _safe(spans["iou_sum"], spans["matched"]),
        "constraints": prf(int(spans["c_tp"]), int(spans["c_fp"]), int(spans["c_fn"])),
        "component_agreement": rate("component_same")(spans),
        "action_agreement": rate("action_same")(spans),
        "modality_agreement": rate("modality_same")(spans),
    }
    return result


def _excluded_synthetic(data: dict[str, Any]) -> set[str]:
    """Synthetic documents left out of learned and annotation results; none in demo mode, where all data is synthetic."""
    return set() if config.DEMO else {d["id"] for d in data["documents"] if d["synthetic"]}


def evaluation(partition: Optional[str]) -> dict[str, Any]:
    """Every metric for one partition (or all), from stored labels and outputs only."""
    data = store.all_for_evaluation(partition)
    everything = data if not partition or partition == "all" else store.all_for_evaluation(None)
    all_names = {d["id"]: d["filename"] for d in everything["documents"]}
    names = {d["id"]: d["filename"] for d in data["documents"]}
    b0_records = [r for r in data["records"] if r["method"] == "b0"]
    b0_audit = [a for a in data["audit"] if a["method"] == "b0"]
    return {
        "partition": partition or "all",
        "documents": len(data["documents"]),
        "synthetic_documents": sum(bool(d["synthetic"]) for d in data["documents"]),
        "demo": config.DEMO,
        "detection": _detection(data["passages"], names, lambda p: p["detected"]),
        "review": _review(b0_records, b0_audit),
        "llm": llm_comparison(everything, all_names),
        "learned": learned_comparison(everything, all_names),
        "by_partition": evaluation_by_partition(everything, all_names),
        "agreement": agreement(everything),
    }


def _tuple(constraint: dict) -> tuple:
    return (constraint.get("operator"), round(constraint["value"], 6) if constraint.get("value") is not None else None, constraint.get("unit"))


def run_regression() -> dict[str, Any]:
    """Run B0 on the synthetic regression sentences and compare with their expectations."""
    cases = json.loads(REGRESSION_PATH.read_text(encoding="utf-8"))
    tp = fp = fn = tn = c_tp = c_fp = c_fn = 0
    failures: list[dict] = []
    for case in cases:
        result = analyze_text(case["text"])
        predicted = any(p["detected"] for p in result["passages"])
        gold = case["is_requirement"]
        tp, fp, fn, tn = tp + (gold and predicted), fp + (not gold and predicted), fn + (gold and not predicted), tn + (not gold and not predicted)

        got = [_tuple(c) for r in result["records"] for c in r["record"]["constraints"]]
        expected = [(c["operator"], c["value"], c["unit"]) for c in case.get("constraints", [])]
        remaining = list(got)
        matched = 0
        for item in expected:
            if item in remaining:
                remaining.remove(item)
                matched += 1
        c_tp, c_fn, c_fp = c_tp + matched, c_fn + len(expected) - matched, c_fp + len(remaining)
        count_ok = "records" not in case or case["records"] == len(result["records"])
        if gold != predicted or matched != len(expected) or remaining or not count_ok:
            failures.append(
                {
                    "text": case["text"],
                    "expected_detected": gold,
                    "detected": predicted,
                    "expected_constraints": expected,
                    "extracted_constraints": got,
                    "expected_records": case.get("records"),
                    "extracted_records": len(result["records"]),
                }
            )
    return {
        "cases": len(cases),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "detection": prf(tp, fp, fn),
        "constraints": prf(c_tp, c_fp, c_fn),
        "constraint_counts": {"tp": c_tp, "fp": c_fp, "fn": c_fn},
        "failures": failures,
    }
