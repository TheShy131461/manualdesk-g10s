@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "MANUAL_OPEN=1"
if "%MANUAL_PORT%"=="" set "MANUAL_PORT=7865"
powershell -NoProfile -Command "try { $c=Invoke-RestMethod ('http://127.0.0.1:%MANUAL_PORT%/config') -TimeoutSec 2; if ($c.title -like '*ManualDesk*') {exit 0} } catch {}; exit 1"
if not errorlevel 1 (
  start "" "http://127.0.0.1:%MANUAL_PORT%/"
  exit /b 0
)
".venv\Scripts\python.exe" -X utf8 app.py
if errorlevel 1 pause
