@echo off
REM Demonstration sans camera : rejoue une video de synthese en boucle,
REM avec la souris a la place du doigt.
cd /d "%~dp0"
title Magic Paper - demonstration
if not exist ".venv\Scripts\python.exe" (
    echo Lancez d'abord run.bat pour installer.
    pause
    exit /b 1
)
if not exist "data\videos\demo_12plus7.avi" (
    echo Generation de la video de demonstration...
    .venv\Scripts\python.exe tools\make_demo.py
)
echo.
echo  Deplacez la SOURIS sur la feuille pour appuyer sur les touches.
echo  q = quitter, h = aide, p = piano.
echo.
.venv\Scripts\python.exe -m magicpaper.app --source data\videos\demo_12plus7.avi --loop --mouse
pause
