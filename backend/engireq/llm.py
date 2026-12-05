"""B3 (constrained-output LLM extractor) and B4 (hybrid: detector, then extractor, then deterministic checks).

B3: for one passage, a language model returns JSON in the shared record schema: whether the passage is a requirement,
and per atomic requirement the component, action or state, condition, exception, negation, constraints (parameter,
operator, value, tolerance, unit, condition, surface words) and the evidence quote with its character offsets in the
passage. Any slot may be null; the prompt forbids filling a value the passage does not state.

B4: a learned detector (B2, else B1; same no-leakage rules as their evaluation) decides which passages are sent to the
extractor. Every record is then checked by the switchable validator (``validate.ValidatorConfig``). Failing records
are kept and marked "abstain" for expert review; nothing is repaired: offsets, quotes, units, operators and types are
stored exactly as the model returned them and only converted from passage to block positions.

Run settings (``RunConfig``): constrained output on/off (strict JSON schema enforced by the provider, or free text),
context window on/off (section header and neighbouring passages), and the gate (none for B3; b2/b1/auto for B4).
Validator ablations need no extra calls: they re-check the stored raw responses.

Data protection: only documents explicitly marked "external use allowed" are sent, and few-shot examples come only
from such documents in the real train split. The API key is read from OPENROUTER_API_KEY and never stored.
Every call is logged (model, prompt template version, decoding settings, few-shot ids, tokens, cost, time, raw response).
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional
from collections.abc import Callable

import httpx

from . import config as engireq_config
from . import store
from .baseline import _TBD, _VAGUE
from .methods.dataset import context_windows
from .units import known_canonical_units
from .validate import FULL, ValidatorConfig, validate_record

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
PROMPT_VERSION = "b3-extract-v2"
FEWSHOT_POSITIVE, FEWSHOT_NEGATIVE, FEWSHOT_SEED = 3, 1, 20261215
DECODING = {"temperature": 0, "top_p": 1, "seed": 20261215, "max_tokens": 2000}
CONTEXT_CHARS = 400
WORKERS = 4
MAX_CANDIDATES = 600
TIMEOUT_S = 180
_TYPES = ["functional", "performance", "interface", "safety", "environmental", "other"]
_MODALITIES = ["mandatory", "recommended", "permitted", "informational"]
_OPERATORS = ["<=", "<", ">=", ">", "="]


class ExtractionRefused(RuntimeError):
    """A run may not start: a restricted document, too few few-shot examples, no detector, or no API key."""


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines into the environment without overriding variables that are already set."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def model_name() -> str:
    """The provider model id, from ENGIREQ_LLM_MODEL."""
    return os.environ.get("ENGIREQ_LLM_MODEL", DEFAULT_MODEL)


def configured() -> bool:
    """True when OPENROUTER_API_KEY is set. The key itself is never read here."""
    return bool(os.environ.get("OPENROUTER_API_KEY"))


@dataclass(frozen=True)
class RunConfig:
    constrained: bool = True
    context: bool = True
    gate: str = "auto"  # "none" (B3: every passage), "b2", "b1" or "auto" (B2 if usable, else B1)

    @property
    def method(self) -> str:
        """B3 when every passage is sent, B4 when a detector chooses the passages."""
        return "B3" if self.gate == "none" else "B4"

    def key(self) -> str:
        """A short name of the run settings, used in traces and evaluation."""
        return f"{'constrained' if self.constrained else 'free'}+{'context' if self.context else 'no-context'}+gate:{self.gate}"


REVIEW_CONFIG = RunConfig()  # the run whose records go to the review screen


# --- output schema and prompt -------------------------------------------------------------------


def _nullable(kind: str, **extra: Any) -> dict[str, Any]:
    return {"type": [kind, "null"], **extra}


def output_schema() -> dict[str, Any]:
    """Strict JSON schema of one answer: every property required (nullable where a slot may be empty), nothing extra."""
    constraint = {
        "type": "object",
        "additionalProperties": False,
        "required": ["parameter", "operator", "value", "tolerance", "unit", "condition", "surface_text", "surface_start", "surface_end"],
        "properties": {
            "parameter": _nullable("string"),
            "operator": {"type": ["string", "null"], "enum": _OPERATORS + [None]},
            "value": _nullable("number"),
            "tolerance": _nullable("number"),
            "unit": {"type": ["string", "null"], "enum": known_canonical_units() + [None]},
            "condition": _nullable("string"),
            "surface_text": {"type": "string"},
            "surface_start": _nullable("integer"),
            "surface_end": _nullable("integer"),
        },
    }
    record = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "quote",
            "quote_start",
            "quote_end",
            "component",
            "action_or_state",
            "negated",
            "condition",
            "exception",
            "requirement_type",
            "constraints",
        ],
        "properties": {
            "quote": {"type": "string"},
            "quote_start": _nullable("integer"),
            "quote_end": _nullable("integer"),
            "component": _nullable("string"),
            "action_or_state": _nullable("string"),
            "negated": {"type": "boolean"},
            "condition": _nullable("string"),
            "exception": _nullable("string"),
            "requirement_type": {"type": "string", "enum": _TYPES},
            "constraints": {"type": "array", "items": constraint},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["is_requirement", "modality", "reason", "records"],
        "properties": {
            "is_requirement": {"type": "boolean"},
            "modality": {"type": "string", "enum": _MODALITIES},
            "reason": {"type": "string"},
            "records": {"type": "array", "items": record},
        },
    }


SYSTEM_PROMPT = f"""You extract engineering design requirements from one passage of a technical document.

Decide whether the passage states a binding requirement:
- Binding (modality "mandatory"): "shall", "must", "is required to", or a stated limit such as "Maximum allowable load: 150 N".
- Not binding: "should" or "is recommended" ("recommended"); "may" or "can" ("permitted"); notes, rationale, examples,
  definitions, headings and descriptions ("informational").

For a binding passage, return one record per atomic obligation ("X shall A, and Y shall B" gives two records).

Copying rules:
- "quote", "component", "action_or_state", "condition", "exception" and every "surface_text" are exact substrings of
  the passage text, with the same spelling, case and spacing.
- "quote_start"/"quote_end" and "surface_start"/"surface_end" are 0-based character offsets into the passage text
  (end exclusive), so that passage[start:end] equals the quoted words exactly.
- Use null for any slot the passage does not state. Never infer, convert, complete or invent a value, unit,
  operator or condition. A missing value stays null.
- The context (section header, previous and next passage), when given, only helps to understand the passage.
  Never quote it, and never take offsets from it.

Constraints: one per numeric limit. operator is one of <=, <, >=, >, =. "not exceed", "no more than", "at most",
"up to", "within", "maximum" mean <=; "at least", "not less than", "no fewer than", "minimum" mean >=. A range
"between A and B" gives two constraints (>= A and <= B) with the same surface_text. unit is one of:
{", ".join(known_canonical_units())}, or null. surface_text holds the words that state the limit, including the
comparator and any "not", for example "not exceed 60 degrees Celsius".

Reply with one JSON object only:
{{"is_requirement": true, "modality": "mandatory", "reason": "short reason", "records": [{{"quote": "...", "quote_start": 0,
"quote_end": 10, "component": null, "action_or_state": null, "negated": false, "condition": null, "exception": null,
"requirement_type": "functional", "constraints": [{{"parameter": null, "operator": "<=", "value": 60, "tolerance": null,
"unit": "degC", "condition": null, "surface_text": "...", "surface_start": 0, "surface_end": 10}}]}}]}}"""


def _user_message(text: str, context: Optional[str]) -> str:
    return json.dumps({"passage": text, **({"context": context} if context else {})}, ensure_ascii=False)


# --- few-shot examples (train split only) ------------------------------------------------------


def _example_answer(passage: dict, records: list[dict]) -> dict[str, Any]:
    """The expected answer for a few-shot passage, from its reviewer-approved records (offsets relative to the passage)."""
    base = passage["start_char"]
    out = []
    for r in records:
        evidence = r["evidence"]
        out.append(
            {
                "quote": evidence["quoted_text"],
                "quote_start": evidence["start_char"] - base,
                "quote_end": evidence["end_char"] - base,
                "component": r.get("component"),
                "action_or_state": r.get("action_or_state"),
                "negated": bool(r.get("negated")),
                "condition": r.get("condition"),
                "exception": r.get("exception"),
                "requirement_type": r.get("requirement_type", "other"),
                "constraints": [
                    {
                        "parameter": c.get("parameter"),
                        "operator": c.get("operator"),
                        "value": c.get("value"),
                        "tolerance": c.get("tolerance"),
                        "unit": c.get("unit"),
                        "condition": c.get("condition"),
                        "surface_text": c["surface_text"],
                        "surface_start": c["start_char"] - base if c.get("start_char") is not None else None,
                        "surface_end": c["end_char"] - base if c.get("end_char") is not None else None,
                    }
                    for c in r.get("constraints", [])
                ],
            }
        )
    return {"is_requirement": bool(records), "modality": passage["modality"] if records else "informational", "reason": "example", "records": out}


def select_examples(pool: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Few-shot examples drawn with a fixed seed from real train documents marked for external use.

    Positives: passages labeled "requirement" whose B0 records were all reviewed and kept (accepted or corrected),
    so the expected answer is human-verified. Negatives: passages labeled "not a requirement". Never the test split.
    """
    pool = store.fewshot_pool() if pool is None else pool
    by_span: dict[str, list[dict]] = {}
    for item in pool["records"]:
        by_span.setdefault(item["record"]["span_id"], []).append(item)
    positives, negatives = [], []
    for p in sorted(pool["passages"], key=lambda x: x["span_id"]):
        items = by_span.get(p["span_id"], [])
        if p["gold_label"] == "requirement" and items and all(i["review_status"] in ("accepted", "edited") for i in items):
            positives.append({"passage": p, "answer": _example_answer(p, [i["record"] for i in items])})
        elif p["gold_label"] == "non_requirement":
            negatives.append({"passage": p, "answer": _example_answer(p, [])})
    if len(positives) < FEWSHOT_POSITIVE or len(negatives) < FEWSHOT_NEGATIVE:
        raise ExtractionRefused(
            f"B3 needs {FEWSHOT_POSITIVE} reviewer-approved requirement passages and {FEWSHOT_NEGATIVE} labeled non-requirement "
            f"passage(s) in real train documents marked for external use; found {len(positives)} and {len(negatives)}."
        )
    generator = random.Random(FEWSHOT_SEED)
    chosen = generator.sample(positives, FEWSHOT_POSITIVE) + generator.sample(negatives, FEWSHOT_NEGATIVE)
    generator.shuffle(chosen)
    return chosen


def build_messages(text: str, context: Optional[str], examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    """System prompt, few-shot example pairs, then the passage (with its context if given)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in examples:  # examples are shown without context, so they never leak neighbouring text
        messages.append({"role": "user", "content": _user_message(example["passage"]["text"], None)})
        messages.append({"role": "assistant", "content": json.dumps(example["answer"], ensure_ascii=False)})
    messages.append({"role": "user", "content": _user_message(text, context)})
    return messages


# --- provider call ------------------------------------------------------------------------------


def request_body(messages: list[dict[str, str]], constrained: bool) -> dict[str, Any]:
    """The provider request: messages, decoding settings and, when constrained, the strict JSON schema."""
    body: dict[str, Any] = {"model": model_name(), "messages": messages, "usage": {"include": True}, **DECODING}
    if constrained:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "requirement_extraction", "strict": True, "schema": output_schema()},
        }
        body["provider"] = {"require_parameters": True}  # only providers that enforce the schema may serve the request
    return body


def post(body: dict[str, Any]) -> dict[str, Any]:
    """Send one request. Retries only transport failures and rate limits, never a well-formed but wrong answer."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ExtractionRefused("No OPENROUTER_API_KEY is configured.")
    headers = {"Authorization": f"Bearer {key}", "X-Title": "EngiReq-AI"}
    last: Exception = RuntimeError("No attempt was made.")
    for attempt in range(3):
        try:
            response = httpx.post(API_URL, json=body, headers=headers, timeout=TIMEOUT_S)
            if response.status_code in (401, 402, 403):
                raise PermissionError(f"Provider refused the request ({response.status_code}).")
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
            data = response.json()
            if "error" in data:
                raise RuntimeError(str(data["error"].get("message", data["error"]))[:300])
            return data
        except PermissionError:
            raise
        except (httpx.HTTPError, ValueError) as error:
            last = error
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Request failed after 3 attempts: {last}")


def parse_answer(content: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Parse the model's JSON. Only a surrounding Markdown code fence is removed; the content is never altered."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (content or "").strip())
    try:
        parsed = json.loads(text)
    except ValueError as error:
        return None, f"not JSON: {error}"
    if not isinstance(parsed, dict):
        return None, "the answer is not a JSON object"
    return parsed, None


# --- records from an answer (no repair) ---------------------------------------------------------


def _offset(base: int, value: Any) -> Any:
    """Passage-relative offset to block position. Anything that is not an integer is kept as given, for the checks."""
    return base + value if isinstance(value, int) and not isinstance(value, bool) else value


def build_records(
    passage: dict, block_text: str, answer: dict[str, Any], document_id: str, sha256: str, method: str, trace: list[str]
) -> list[dict[str, Any]]:
    """Records exactly as the model answered, converted to block positions. Invalid output stays invalid."""
    base = passage["start_char"]
    raw_records = answer.get("records") if isinstance(answer.get("records"), list) else []
    records = []
    for index, raw in enumerate(raw_records, start=1):
        if not isinstance(raw, dict):
            raw = {}
        notes = list(trace)
        flags: list[str] = []
        quote = raw.get("quote")
        start, end = _offset(base, raw.get("quote_start")), _offset(base, raw.get("quote_end"))
        if raw.get("quote_start") is None or raw.get("quote_end") is None:
            # No offsets were stated: the passage bounds stand in, and the span check compares the quote with them.
            start, end = passage["start_char"], passage["end_char"]
            flags.append("span_not_stated")
            notes.append("evidence: the model gave no offsets; passage bounds used for the check")
        elif (
            isinstance(quote, str)
            and isinstance(start, int)
            and isinstance(end, int)
            and block_text[start:end] != quote
            and quote
            and block_text.find(quote, passage["start_char"], passage["end_char"]) != -1
        ):
            notes.append("evidence: the quote occurs in the passage, but not at the stated offsets (not repaired)")
        constraints = []
        for item in raw.get("constraints") if isinstance(raw.get("constraints"), list) else []:
            item = item if isinstance(item, dict) else {}
            constraints.append(
                {
                    "parameter": item.get("parameter"),
                    "operator": item.get("operator"),
                    "value": item.get("value"),
                    "tolerance": item.get("tolerance"),
                    "unit": item.get("unit"),
                    "condition": item.get("condition"),
                    "surface_text": item.get("surface_text"),
                    "start_char": _offset(base, item.get("surface_start")),
                    "end_char": _offset(base, item.get("surface_end")),
                }
            )
        if isinstance(quote, str):
            if _VAGUE.search(quote):
                flags.append("vague_term")
            if _TBD.search(quote):
                flags.append("tbd_value")
        lower = [c["value"] for c in constraints if c["operator"] in (">=", ">") and isinstance(c["value"], (int, float))]
        upper = [c["value"] for c in constraints if c["operator"] in ("<=", "<") and isinstance(c["value"], (int, float))]
        if lower and upper and len({c["unit"] for c in constraints}) == 1 and max(lower) > min(upper):
            flags.append("conflicting_threshold")
        records.append(
            {
                "requirement_id": f"ai_{passage['span_id'].replace(':', '_')}_{index:02d}",
                "document_id": document_id,
                "source_sha256": sha256,
                "span_id": passage["span_id"],
                "source_label": None,
                "is_requirement": True,
                "modality": answer.get("modality") if answer.get("modality") in _MODALITIES else "mandatory",
                "requirement_type": raw.get("requirement_type"),
                "component": raw.get("component"),
                "action_or_state": raw.get("action_or_state"),
                "negated": raw.get("negated", False),
                "condition": raw.get("condition"),
                "exception": raw.get("exception"),
                "constraints": constraints,
                "evidence": {
                    "page": passage.get("page"),
                    "section": passage.get("section"),
                    "block_id": passage["block_id"],
                    "start_char": start,
                    "end_char": end,
                    "quoted_text": quote,
                    "rects": passage.get("rects") or [],
                },
                "quality_flags": sorted(set(flags)),
                "trace": notes,
                "method": method,
            }
        )
    return records


def misplaced_quotes(records: list[dict]) -> int:
    """Diagnostic only: records whose quote is in the passage but not at the stated offsets."""
    return sum(any("not at the stated offsets" in t for t in r.get("trace", [])) for r in records)


# --- gate ---------------------------------------------------------------------------------------


def gate_decisions(document: dict, passages: list[dict], gate: str) -> tuple[str, dict[str, Any], str]:
    """Detector decisions for B4 under the no-leakage rules. Returns (detector used, decisions, its manifest hash)."""
    from .methods import b1_tfidf, b2_distilbert

    loaders = {"b2": b2_distilbert.load, "b1": b1_tfidf.load}
    order = ["b2", "b1"] if gate == "auto" else [gate]
    reasons = []
    for name in order:
        model = loaders[name]()
        if model is None:
            reasons.append(f"{name.upper()} is not trained")
            continue
        decisions, _ = model.decide(passages, {document["id"]: document["partition"]})
        if decisions:
            return name, decisions, model.manifest["manifest_hash"]
        reasons.append(f"{name.upper()} has no usable scores for this document")
    raise ExtractionRefused("B4 needs a detector: " + "; ".join(reasons) + ".")


# --- runs ---------------------------------------------------------------------------------------


def scope(passages: list[dict], page_from: Optional[int], page_to: Optional[int]) -> list[dict]:
    """The passages on the requested pages."""
    return [p for p in passages if (page_from is None or (p["page"] or 0) >= page_from) and (page_to is None or (p["page"] or 0) <= page_to)]


def plan_run(document: dict, page_from: Optional[int], page_to: Optional[int], config: RunConfig) -> dict[str, Any]:
    """What a run would send, without sending anything. Raises ExtractionRefused when it may not start."""
    if not document.get("external_ok"):
        raise ExtractionRefused("This document is not marked for external use, so no text from it may be sent to an external provider.")
    all_passages = store.list_passages(document["id"])
    in_range = scope(all_passages, page_from, page_to)
    gate_info: dict[str, Any] = {"gate": "none"}
    if config.gate == "none":
        send = in_range
    else:
        detector, decisions, manifest_hash = gate_decisions(document, all_passages, config.gate)
        send = [p for p in in_range if p["span_id"] in decisions and decisions[p["span_id"]].is_requirement]
        gate_info = {
            "gate": detector,
            "manifest_hash": manifest_hash,
            # passages the detector cannot score without leakage are neither sent nor counted as negatives
            "unscored_spans": [p["span_id"] for p in in_range if p["span_id"] not in decisions],
            "positive": len(send),
            "negative": sum(p["span_id"] in decisions and not decisions[p["span_id"]].is_requirement for p in in_range),
        }
    return {"passages": all_passages, "in_range": in_range, "send": send, "gate": gate_info}


def settings(config: RunConfig, examples: list[dict[str, Any]], gate: dict[str, Any]) -> dict[str, Any]:
    """Everything that defines a run, logged with every call."""
    return {
        "config": asdict(config),
        "demo": engireq_config.DEMO,
        "method": config.method,
        "decoding": DECODING,
        "context_chars": CONTEXT_CHARS if config.context else 0,
        "fewshot_spans": [e["passage"]["span_id"] for e in examples],
        "fewshot_seed": FEWSHOT_SEED,
        "gate": gate,
    }


def start_run(document: dict, page_from: Optional[int], page_to: Optional[int], config: RunConfig = REVIEW_CONFIG, background: bool = True) -> dict:
    """Check, plan and start an AI run (in the background by default). Raises ExtractionRefused."""
    if not configured():
        raise ExtractionRefused("No OPENROUTER_API_KEY is configured on the server.")
    plan = plan_run(document, page_from, page_to, config)
    if not plan["send"] and config.gate == "none":
        raise ValueError("No passages in this page range.")
    if len(plan["send"]) > MAX_CANDIDATES:
        raise ValueError(f"{len(plan['send'])} passages exceed the cap of {MAX_CANDIDATES}. Choose a smaller page range.")
    examples = select_examples()
    run_settings = settings(config, examples, plan["gate"])
    run_id = store.create_run(document["id"], model_name(), PROMPT_VERSION, page_from, page_to, len(plan["send"]), len(plan["send"]), run_settings)
    if run_id is None:
        raise RuntimeError("An AI run is already in progress for this document.")
    args = (run_id, document, plan, config, examples, run_settings)
    if background:
        threading.Thread(target=_execute, args=args, daemon=True).start()
    else:
        _execute(*args)
    return store.latest_run(document["id"])  # type: ignore[return-value]


def call_one(
    passage: dict, context: Optional[str], examples: list[dict[str, Any]], config: RunConfig, log: Callable[..., None]
) -> tuple[str, Optional[dict[str, Any]], dict[str, Any]]:
    """One provider call for one passage. Returns (status, parsed answer or None, usage), and logs the call."""
    started = time.monotonic()
    body = request_body(build_messages(passage["text"], context, examples), config.constrained)
    content, usage, status, error = None, {}, "ok", None
    try:
        data = post(body)
        usage = data.get("usage") or {}
        content = data["choices"][0]["message"]["content"] or ""
        answer, error = parse_answer(content)
        if answer is None:
            status = "invalid_output"
    except PermissionError:
        raise
    except Exception as failure:  # one failed call must not lose the rest of the run
        answer, status, error = None, "error", str(failure)[:300]
    log(
        status=status,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cost=float(usage.get("cost") or 0),
        elapsed_ms=int((time.monotonic() - started) * 1000),
        response=content,
        error=error,
    )
    return status, answer, usage


def _execute(
    run_id: int, document: dict, plan: dict[str, Any], config: RunConfig, examples: list[dict[str, Any]], run_settings: dict[str, Any]
) -> None:
    started = time.monotonic()
    contexts = context_windows(plan["passages"], CONTEXT_CHARS) if config.context else {}
    blocks = store.block_texts(document["id"])
    answers: dict[str, tuple[str, Optional[dict]]] = {}
    lock = threading.Lock()

    def work(passage: dict) -> None:
        def log(**fields: Any) -> None:
            store.log_call(run_id, document["id"], passage["span_id"], model_name(), PROMPT_VERSION, run_settings, **fields)
            store.progress_run(run_id, fields["status"] != "ok", fields["prompt_tokens"], fields["completion_tokens"], fields["cost"])

        status, answer, _ = call_one(passage, contexts.get(passage["span_id"]), examples, config, log)
        with lock:
            answers[passage["span_id"]] = (status, answer)

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for future in [pool.submit(work, p) for p in plan["send"]]:
                future.result()
        elapsed = int((time.monotonic() - started) * 1000)
        if plan["send"] and all(status == "error" for status, _ in answers.values()):
            store.finish_run(run_id, "failed", elapsed, error="Every call failed; see the call log.")
            return
        decisions, records = interpret(document, plan, answers, blocks, config, FULL)
        if config == REVIEW_CONFIG:
            store.replace_ai_results(document["id"], run_id, decisions, records)
        store.finish_run(run_id, "done", elapsed, len(records))
    except Exception as error:
        store.finish_run(run_id, "failed", int((time.monotonic() - started) * 1000), error=str(error)[:400])


def interpret(
    document: dict,
    plan: dict[str, Any],
    answers: dict[str, tuple[str, Optional[dict]]],
    blocks: dict[str, str],
    config: RunConfig,
    checks: ValidatorConfig,
) -> tuple[list[tuple], list[dict]]:
    """Passage decisions and validated records from a run's answers. Gated-out passages are decided by the detector."""
    method = f"{config.method}:{model_name()}@{PROMPT_VERSION}[{config.key()}]"
    sent = {p["span_id"] for p in plan["send"]}
    decisions: list[tuple] = []
    records: list[dict] = []
    for p in plan["in_range"]:
        if p["span_id"] not in sent:
            decisions.append(
                (p["span_id"], "gated_out", False, "informational", f"Not sent: the {plan['gate']['gate'].upper()} detector says not a requirement")
            )
            continue
        status, answer = answers.get(p["span_id"], ("error", None))
        if answer is None:
            decisions.append((p["span_id"], status, None, None, "No usable answer"))
            continue
        is_requirement = answer.get("is_requirement") is True
        modality = answer.get("modality") if answer.get("modality") in _MODALITIES else None
        decisions.append((p["span_id"], "decided", is_requirement, modality, str(answer.get("reason") or "")[:240]))
        if is_requirement:
            trace = [f"model:{model_name()}", f"prompt:{PROMPT_VERSION}", f"run:{config.key()}"]
            for record in build_records(p, blocks[p["block_id"]], answer, document["id"], document["sha256"], method, trace):
                records.append({"record": record, "validation": validate_record(record, blocks[p["block_id"]], checks)})
    return decisions, records


def analyze_text(passages: list[dict], block_text: str) -> tuple[list[tuple], list[dict]]:
    """Playground: typed text (not a stored document) through B3 with the review settings. Few-shot examples only
    come from documents marked for external use; without enough of them the request is refused."""
    examples = select_examples()
    config = RunConfig(gate="none")
    run_settings = settings(config, examples, {"gate": "none"})
    contexts = context_windows(passages, CONTEXT_CHARS)
    answers = {}
    for p in passages:

        def log(p=p, **fields: Any) -> None:
            store.log_call(None, "playground", p["span_id"], model_name(), PROMPT_VERSION, run_settings, **fields)

        status, answer, _ = call_one(p, contexts.get(p["span_id"]), examples, config, log)
        answers[p["span_id"]] = (status, answer)
    plan = {"in_range": passages, "send": passages, "gate": {"gate": "none"}}
    document = {"id": "playground", "sha256": "0" * 64}
    return interpret(document, plan, answers, {passages[0]["block_id"]: block_text}, config, FULL)


def latest_run(document_id: str) -> Optional[dict]:
    """The most recent AI run of a document."""
    return store.latest_run(document_id)
