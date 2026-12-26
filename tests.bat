@echo off
REM Lance toute la suite de tests automatiques.
cd /d "%~dp0"
title Magic Paper - tests
if not exist ".venv\Scripts\python.exe" (
    echo Lancez d'abord run.bat pour installer.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m pytest tests -v
pause
