@echo off
setlocal
cd /d "%~dp0"
echo === Setup (needs internet, only once) ===

set "PY="
for %%V in (3.11 3.12 3.13) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo Python 3.11, 3.12 or 3.13 was not found.
  echo Install 64-bit Python 3.11 from https://www.python.org/downloads/
  echo Tick "Add python.exe to PATH" in the installer, then run this file again.
  goto :fail
)
echo Using %PY%

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1 || (
    echo The .venv folder was copied from another computer and does not work here.
    echo Delete the .venv folder, then run this file again.
    goto :fail
  )
) else (
  %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"

where nvidia-smi >nul 2>&1
if errorlevel 1 (
  echo No NVIDIA GPU found: installing the CPU version of PyTorch.
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :fail
) else (
  echo NVIDIA GPU found: installing the GPU version of PyTorch ^(large download^).
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail
  "%VPY%" -c "import torch; (torch.ones(2, 2).cuda() @ torch.ones(2, 2).cuda()).cpu()" >nul 2>&1 || (
    echo This GPU needs an older CUDA build: installing that instead.
    "%VPY%" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126 || goto :fail
  )
)
"%VPY%" -m pip install -r requirements.txt || goto :fail

echo.
echo === Quick test of every step on a tiny sample ===
"%VPY%" run_all.py --check || goto :fail
echo.
echo SETUP COMPLETE. Now double-click 2_RUN.bat
pause
exit /b 0

:fail
echo.
echo SETUP DID NOT FINISH. Read the message above.
pause
exit /b 1
