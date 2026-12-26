@echo off
REM ====================================================================
REM  Magic Paper - double-cliquez ce fichier.
REM  Installe ce qui manque (venv, bibliotheques, modele) puis demarre.
REM ====================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Magic Paper

echo.
echo   ===========================================
echo      MAGIC PAPER - calculatrice de papier
echo   ===========================================
echo.

REM ---------- 1. trouver Python 3.12 (ou 3.10-3.13) -------------------
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "print(1)" >nul 2>&1
        if !errorlevel! equ 0 set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2]>=(3,10) else 1)" >nul 2>&1
    if !errorlevel! equ 0 set "PY=python"
)
if not defined PY (
    echo [ERREUR] Python 3.10 ou plus recent est introuvable.
    echo          Installez-le depuis https://www.python.org/downloads/
    echo          en cochant "Add Python to PATH".
    pause
    exit /b 1
)
echo [1/4] Python trouve : %PY%

REM ---------- 2. environnement virtuel --------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creation de l'environnement virtuel ^(une seule fois^)...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERREUR] Creation du venv impossible.
        pause
        exit /b 1
    )
) else (
    echo [2/4] Environnement virtuel deja present.
)
set "VPY=.venv\Scripts\python.exe"

REM ---------- 3. bibliotheques ----------------------------------------
"%VPY%" -c "import cv2, torch, numpy, mediapipe, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo [3/4] Installation des bibliotheques ^(quelques minutes la 1re fois^)...
    "%VPY%" -m pip install --upgrade pip --quiet
    echo       - PyTorch ^(version CPU^)
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet
    echo       - OpenCV, MediaPipe, matplotlib, scipy, pytest
    "%VPY%" -m pip install opencv-python mediapipe matplotlib scipy pytest requests --quiet
    if errorlevel 1 (
        echo [ERREUR] Installation impossible. Verifiez votre connexion.
        pause
        exit /b 1
    )
) else (
    echo [3/4] Bibliotheques deja installees.
)

REM ---------- 4. modele -----------------------------------------------
if not exist "models\cnn16.pt" (
    echo [4/4] Modele absent : entrainement ^(~10 minutes, une seule fois^)...
    echo       Telechargement de MNIST et HASYv2 au passage.
    "%VPY%" -m magicpaper.train --epochs 15 --per-class 1400
    if errorlevel 1 (
        echo [ERREUR] L'entrainement a echoue.
        pause
        exit /b 1
    )
) else (
    echo [4/4] Modele deja entraine.
)

echo.
echo   -------------------------------------------
echo    Demarrage. Dans la fenetre :
echo      q = quitter     h = aide      r = re-verrouiller
echo      c = effacer     m = cliquer les 4 coins
echo      p = mode piano
echo   -------------------------------------------
echo.

REM Arguments : "run.bat" seul = camera 0 ; "run.bat 1" = camera 1 ;
REM "run.bat chemin\video.avi" = fichier ; sinon on passe les options telles
REM quelles ("run.bat --mouse", "run.bat --source 1 --no-sound", ...).
set "ARGS=%*"
set "APPARGS=--source 0"
if not "!ARGS!"=="" (
    set "FIRST=!ARGS:~0,1!"
    if "!FIRST!"=="-" (
        set "APPARGS=!ARGS!"
    ) else (
        set "APPARGS=--source !ARGS!"
    )
)
"%VPY%" -m magicpaper.app !APPARGS!
set "CODE=!errorlevel!"
if not "!CODE!"=="0" (
    echo.
    echo [INFO] L'application s'est arretee avec le code !CODE!.
    echo        Si la camera est introuvable, essayez :
    echo            run.bat 1
    echo        ou, sans camera du tout :
    echo            run_demo.bat
    echo.
    pause
)
endlocal
