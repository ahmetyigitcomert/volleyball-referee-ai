@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" panel.py
if errorlevel 1 (
  echo.
  echo Panel hata ile kapandi. Yukaridaki mesaji kontrol edin.
  pause
)
