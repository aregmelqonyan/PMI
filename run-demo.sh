#!/usr/bin/env bash
# Start EngiReq-AI on the synthetic demo workspace: http://127.0.0.1:8001 (the real app uses port 8000).
# The demo lives in backend/demo-data/ and never touches backend/data/. Rebuild it with: ./run-demo.sh --rebuild
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x backend/.venv/bin/python ] || [ ! -d frontend/node_modules ]; then
  echo "Run ./run.sh once first, so the Python environment and the frontend packages are installed." >&2
  exit 1
fi

export ENGIREQ_DATA_DIR="$PWD/backend/demo-data"
export ENGIREQ_DEMO=1

if [ "${1:-}" = "--rebuild" ]; then
  backend/.venv/bin/python backend/demo/build_demo.py --reset
elif [ ! -f backend/demo-data/engireq.sqlite3 ]; then
  backend/.venv/bin/python backend/demo/build_demo.py
fi

(cd frontend && npm run build)

echo "EngiReq-AI DEMO is running at http://127.0.0.1:8001 (Ctrl+C to stop). All data here is synthetic."
cd backend
exec .venv/bin/python -m uvicorn engireq.api:app --host 127.0.0.1 --port 8001 --no-access-log
