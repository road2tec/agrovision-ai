#!/usr/bin/env bash
# Starts the API + web UI on http://localhost:8000 (FastAPI serves the built React app from dist/).
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first"; exit 1; }
[ -f dist/index.html ] || npm run build
echo "Open http://localhost:8000   (API docs: http://localhost:8000/docs)"
exec .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
