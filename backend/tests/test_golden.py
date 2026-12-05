"""Characterization guardrail: B0 and validator outputs must stay identical to the captured golden files.

A failure here means extraction, validation or parsing output changed. That is never fixed by re-capturing
silently: the change must be reported and decided on first (see tests/golden/capture.py).
"""

import json
import os
import sys
import tempfile
from pathlib import Path

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))

import pytest  # noqa: E402

import capture  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden"


@pytest.fixture(scope="module")
def current():
    return {name: capture.normalized(value) for name, value in capture.compute().items()}


@pytest.mark.parametrize("name", capture.FILES)
def test_output_matches_golden(name, current):
    expected = json.loads((GOLDEN / name).read_text(encoding="utf-8"))
    if isinstance(expected, list):
        assert len(current[name]) == len(expected)
        for got, want in zip(current[name], expected, strict=False):
            assert got == want, f"{name}: output changed for {want.get('text') or want.get('case')!r}"
    else:
        for key in expected:
            assert current[name][key] == expected[key], f"{name}: '{key}' changed"
        assert set(current[name]) == set(expected)
