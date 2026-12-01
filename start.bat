@echo off
REM Starts the API + web UI on http://localhost:8000 (FastAPI serves the built React app from dist\).
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run setup.bat first. & exit /b 1 )
if not exist dist\index.html ( call npm run build || exit /b 1 )
echo Open http://localhost:8000   (API docs: http://localhost:8000/docs)
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
