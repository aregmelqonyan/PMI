"""Test-wide settings, applied before any engireq module is imported.

Every test run uses a fresh temporary data directory, never backend/data. Rate limits are raised so that the many
uploads in the tests are not throttled; tests/test_service.py checks the limits themselves.
"""

import os
import tempfile

if not os.environ.get("ENGIREQ_DATA_DIR"):  # an empty value would point the store at the working directory
    os.environ["ENGIREQ_DATA_DIR"] = tempfile.mkdtemp(prefix="engireq-test-")
for name in ("ENGIREQ_UPLOADS_PER_MINUTE", "ENGIREQ_AI_RUNS_PER_MINUTE", "ENGIREQ_REQUESTS_PER_MINUTE"):
    os.environ.setdefault(name, "100000")
