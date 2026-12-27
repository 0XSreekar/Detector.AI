@echo off
title Capacitor QC - install
cd /d "%~dp0.."
py -3.12 -c "" >nul 2>nul
if errorlevel 1 (
  echo Python 3.12 is missing. Windows installs it now.
  winget install -e --id Python.Python.3.12
  echo.
  echo Close this window, then double-click INSTALL.bat again.
  pause
  exit /b 1
)
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" winget install -e --id Microsoft.VCRedist.2015+.x64
if not exist venv\Scripts\python.exe py -3.12 -m venv venv
if errorlevel 1 goto bad
echo Installing the programs. This downloads several hundred MB.
venv\Scripts\python -m pip install -r requirements.txt
if errorlevel 1 goto bad
echo Loading the reading models once.
set PYTHONPATH=backend
set PYTHONUTF8=1
venv\Scripts\python -c "from capqc.ocr_engine import BackupReader, PrimaryReader; import numpy as np; x = np.full((48, 320, 3), 255, np.uint8); PrimaryReader().read_line(x); BackupReader().read_line(x)"
if errorlevel 1 goto bad
echo.
echo READY. Double-click START.bat in the windows folder
pause
exit /b 0
:bad
echo.
echo The installation did not finish. Take a photo of this window.
pause
exit /b 1
