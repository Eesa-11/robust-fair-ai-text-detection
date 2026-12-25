@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run 1_SETUP.bat first.
  pause
  exit /b 1
)
echo Keep the computer plugged in and awake.
echo You can close this window at any time: running it again continues where it stopped.
".venv\Scripts\python.exe" run_all.py %*
pause
