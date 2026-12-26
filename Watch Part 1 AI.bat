@echo off
title Part 1 AI
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 (
  echo Python is missing. Install it and tick "Add python.exe to PATH". See step 1 in the instructions.
  pause
  exit /b
)
python -m pip install -q --disable-pip-version-check -r requirements.txt
set "speed=1"
set "laps=3"
set /p "speed=Speed? 1 is normal, 2 is twice as fast. Press Enter for 1: "
set /p "laps=How many laps? Press Enter for 3: "
python drive.py part1 --speed %speed% --laps %laps%
pause
