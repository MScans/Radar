@echo off
REM Double-click to run Radar. The first run installs everything it needs (a few minutes).
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
if not exist ".venv\Scripts\python.exe" (
  echo First run: installing the tools, please wait...
  %PY% -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
".venv\Scripts\python.exe" job_hunter.py %*
echo.
echo Finished. The full log is saved in last_run.log
pause
