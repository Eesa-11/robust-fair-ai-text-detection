@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run 1_SETUP.bat first.
  pause
  exit /b 1
)
echo Starting the demo UI. The browser will open automatically.
echo Close this window or press Ctrl+C to stop the demo.
".venv\Scripts\python.exe" demo_ui.py
pause
