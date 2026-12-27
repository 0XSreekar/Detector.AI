@echo off
title Capacitor QC
cd /d "%~dp0.."
if not exist venv\Scripts\python.exe (
  echo Double-click INSTALL.bat first.
  pause
  exit /b 1
)
set PYTHONPATH=backend
set PYTHONUTF8=1
echo The page opens by itself in 20 seconds. If it is empty, press F5.
echo Close this window to stop the app.
start "" /min cmd /c "timeout /t 20 /nobreak >nul & start http://127.0.0.1:8000"
venv\Scripts\python -m capqc.main --source webcam %*
pause
