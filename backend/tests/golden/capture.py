"""Golden outputs of B0 and the validator, used as a characterization guardrail.

Run once to capture (from backend/):  .venv/bin/python -I tests/golden/capture.py
tests/test_golden.py recomputes the same outputs and requires them to be identical, so any change to extraction,
validation or parsing output is caught. Re-capture only on purpose, after a reviewed decision to change behaviour.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
if not os.environ.get("ENGIREQ_DATA_DIR"):
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-golden-")
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "tests"))

from engireq.baseline import extract  # noqa: E402
from engireq.parse import parse_pdf  # noqa: E402
from engireq.pipeline import analyze_text  # noqa: E402
from engireq.sample import build_sample_pdf  # noqa: E402
from engireq.validate import validate_record  # noqa: E402

FILES = ("sample.json", "regression.json", "hardening.json", "validator.json")


def sample_output() -> dict:
    """B0 and the validator on the synthetic sample PDF, exactly as ingestion runs them (without storage)."""
    content = build_sample_pdf()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.pdf"
        path.write_bytes(content)
        parsed = parse_pdf(str(path))
    texts = {b.block_id: b.text for b in parsed.blocks}
    import hashlib

    sha256 = hashlib.sha256(content).hexdigest()
    passages, records = extract(parsed.blocks, f"doc_{sha256[:10]}", sha256)
    return {
        "sha256": sha256,
        "pages": parsed.pages,
        "warnings": parsed.warnings,
        "blocks": [{"block_id": b.block_id, "page": b.page, "text": b.text} for b in parsed.blocks],
        "passages": [p.model_dump() for p in passages],
        "records": [{"record": r.model_dump(), "validation": validate_record(r.model_dump(), texts[r.evidence.block_id])} for r in records],
    }


def regression_output() -> list:
    cases = json.loads((BACKEND / "fixtures" / "regression.json").read_text(encoding="utf-8"))
    return [{"text": c["text"], "output": analyze_text(c["text"])} for c in cases]


def hardening_output() -> list:
    import test_hardening

    texts = [param.values[0] for param in test_hardening.B0_CASES + test_hardening.KNOWN_FAILURES]
    return [{"text": t, "output": analyze_text(t)} for t in texts]


def validator_output() -> list:
    import test_hardening

    rows = []
    for name, text, mutate, _ in test_hardening.VALIDATOR_CASES:
        result = analyze_text(text)
        record = copy.deepcopy(result["records"][0]["record"])
        mutate(record)
        rows.append({"case": name, "validation": validate_record(record, result["source"])})
    return rows


def compute() -> dict[str, object]:
    return {
        "sample.json": sample_output(),
        "regression.json": regression_output(),
        "hardening.json": hardening_output(),
        "validator.json": validator_output(),
    }


def normalized(value: object) -> object:
    """The JSON form, so captured and recomputed outputs compare the same way."""
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    for name, value in compute().items():
        (HERE / name).write_text(json.dumps(normalized(value), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"captured {name}")
