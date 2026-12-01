@echo off
cd /d "%~dp0"
py -3 lora_organizer.py
if errorlevel 1 (
  echo.
  echo Could not start LoRA Organizer. Check that Python 3.10+ is installed with Tkinter.
  pause
)
