@echo off
rem Starts the service and opens its page in the browser. Stop with Ctrl+C.
setlocal
cd /d "%~dp0"
if not exist ".venv\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
set "PATH=%~dp0.venv;%~dp0.venv\Library\bin;%~dp0.venv\Scripts;%PATH%"
start "" /b cmd /c "ping -n 16 127.0.0.1 >nul & start http://localhost:8000"
".venv\python.exe" -m uvicorn sla.api.main:app --port 8000
