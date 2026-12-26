@echo off
title Practice mode
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is missing. Install it and tick "Add python.exe to PATH". See step 1 in the instructions.
  pause
  exit /b
)
python -m pip install -q --disable-pip-version-check -r requirements.txt
python -c "import torch" >nul 2>&1
if errorlevel 1 (
  echo Installing what training needs. It is about 3 GB, so this can take a while...
  python -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu126
)
cd training_code\part2
python run.py --toy 600
pause
