@echo off
REM Build-Script fuer PixelNebula EXE

echo ========================================
echo  PixelNebula EXE Build
echo ========================================
echo.

set PYTHON=py
"%PYTHON%" --version >nul 2>&1
if errorlevel 1 set PYTHON=python

echo [1/4] Pruefe Abhaengigkeiten...
%PYTHON% -c "import numpy, cv2, skimage, astropy, scipy, PIL" 2>nul
if errorlevel 1 (
    echo FEHLER: Abhaengigkeiten fehlen. Bitte zuerst:
    echo   %PYTHON% -m pip install -r requirements.txt
    if not defined PN_NO_PAUSE pause
    exit /b 1
)

echo [2/4] Pruefe Icon...
if not exist "assets\PixelNebula.ico" (
    echo Icon fehlt. Generiere Icon...
    %PYTHON% generate_icon.py
    if errorlevel 1 (
        echo FEHLER beim Icon-Generator!
        if not defined PN_NO_PAUSE pause
        exit /b 1
    )
)

echo [3/4] Baue EXE mit PyInstaller...
"%PYTHON%" -m PyInstaller --clean --noconfirm PixelNebula.spec

if errorlevel 1 (
    echo.
    echo FEHLER beim Build!
    if not defined PN_NO_PAUSE pause
    exit /b 1
)

echo.
echo [4/4] Build abgeschlossen!
echo.
echo Die EXE befindet sich in: dist\PixelNebula.exe
echo.
if not defined PN_NO_PAUSE pause
