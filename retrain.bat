@echo off
REM Capture de VOTRE ecriture puis reentrainement, en une commande.
cd /d "%~dp0"
title Magic Paper - reentrainement
if not exist ".venv\Scripts\python.exe" (
    echo Lancez d'abord run.bat pour installer.
    pause
    exit /b 1
)
echo.
echo  Dessinez une feuille avec cette disposition :
echo        7  8  9  div
echo        4  5  6  x
echo        1  2  3  -
echo        C  0  =  +
echo  ESPACE enregistre les 16 symboles. Recommencez avec plusieurs
echo  feuilles / angles / eclairages, puis q pour entrainer.
echo.
pause
.venv\Scripts\python.exe tools\capture_handwriting.py --train %1 %2
pause
