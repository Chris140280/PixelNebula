@echo off
REM PixelNebula Starter fuer Windows

echo Starting PixelNebula...

REM Python finden: py-Launcher bevorzugt, sonst python im PATH
set PYTHON=py
"%PYTHON%" --version >nul 2>&1
if errorlevel 1 set PYTHON=python

"%PYTHON%" --version >nul 2>&1
if errorlevel 1 (
    echo Python ist nicht installiert oder nicht im PATH.
    echo Bitte installiere Python 3.9+ von https://www.python.org/downloads/
    pause
    exit /b 1
)

REM Prüfe ob Abhängigkeiten installiert sind
"%PYTHON%" -c "import numpy, cv2, skimage" >nul 2>&1
if errorlevel 1 (
    echo Installiere Abhängigkeiten...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Fehler bei der Installation der Abhängigkeiten.
        pause
        exit /b 1
    )
)

REM Starte die Anwendung
"%PYTHON%" main.py

pause
