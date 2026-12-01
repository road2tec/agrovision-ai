#!/usr/bin/env bash
# AgroVision AI - one-time setup (Linux/macOS). Requires Python 3.10-3.12, Node.js 18+, MongoDB on localhost:27017.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Python 3.10-3.12 required"'
command -v node >/dev/null || { echo "Node.js is required"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
npm install --no-audit --no-fund
npm run build
[ -f models/best.pt ] || echo "[WARN] models/best.pt not found - train one: .venv/bin/python scripts/train.py --model yolov8n (see README)"
.venv/bin/python -c "import sys; sys.path.insert(0,'.'); from backend.app import db; db.init_db(); print('MongoDB OK: database initialised')" \
  || { echo "Cannot reach MongoDB. Start it and re-run."; exit 1; }
echo "Setup complete. Start with ./start.sh"
