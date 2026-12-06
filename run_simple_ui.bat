@echo off
title Drone Hawk X - Simple UI
cd /d "%~dp0backend"
set PYTHON_CMD=python
if exist "%~dp0.venv\Scripts\python.exe" (
    set PYTHON_CMD="%~dp0.venv\Scripts\python.exe"
)
echo Starting Drone Hawk X Simple UI on http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
%PYTHON_CMD% -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
