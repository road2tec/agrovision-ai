@echo off
REM AgroVision AI - one-time setup (Windows). Requires Python 3.10, Node.js 18+, and a running MongoDB (localhost:27017).
setlocal
cd /d "%~dp0"

python --version 2>nul | findstr /r "3\.1[0-2]" >nul || (echo [ERROR] Python 3.10-3.12 is required. & exit /b 1)
where node >nul 2>nul || (echo [ERROR] Node.js is required. & exit /b 1)

if not exist .venv ( python -m venv .venv || exit /b 1 )
call .venv\Scripts\python.exe -m pip install --upgrade pip || exit /b 1
call .venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || exit /b 1

call npm install --no-audit --no-fund || exit /b 1
call npm run build || exit /b 1

if not exist models\best.pt (
  echo [WARN] models\best.pt not found - train one:  .venv\Scripts\python scripts\train.py --model yolov8n   ^(see README^)
)
call .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'.'); from backend.app import db; db.init_db(); print('MongoDB OK: database initialised')" || (echo [ERROR] Cannot reach MongoDB. Start the MongoDB service and re-run. & exit /b 1)
echo.
echo Setup complete. Start the app with start.bat
