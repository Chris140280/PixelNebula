@echo off
REM Build-Script fuer das PixelNebula Setup (Inno Setup 6)
REM Voraussetzung: dist\PixelNebula.exe existiert (zuerst build_exe.bat)

echo ========================================
echo  PixelNebula Setup Build (Inno Setup)
echo ========================================
echo.

echo [1/3] Pruefe EXE...
if not exist "dist\PixelNebula.exe" (
    echo FEHLER: dist\PixelNebula.exe fehlt.
    echo Bitte zuerst build_exe.bat ausfuehren.
    if not defined PN_NO_PAUSE pause
    exit /b 1
)

echo [2/3] Kopiere Dokumentdateien nach dist...
copy /Y HANDBUCH.md dist\HANDBUCH.md >nul
copy /Y THIRD_PARTY_LICENSES.md dist\THIRD_PARTY_LICENSES.md >nul
copy /Y LICENSE dist\LICENSE >nul

echo [3/3] Suche Inno Setup Compiler...
set ISCC=
if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if exist "C:\Program Files\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" (
    echo.
    echo FEHLER: Inno Setup 6 wurde nicht gefunden.
    echo Bitte installieren von: https://jrsoftware.org/isinfo.php
    echo Danach build_setup.bat erneut ausfuehren.
    if not defined PN_NO_PAUSE pause
    exit /b 1
)

echo Kompiliere Setup mit: %ISCC%
"%ISCC%" PixelNebula.iss
if errorlevel 1 (
    echo.
    echo FEHLER beim Setup-Build!
    if not defined PN_NO_PAUSE pause
    exit /b 1
)

echo.
echo ========================================
echo  Setup fertig!
echo  Ergebnis: dist\PixelNebula-Setup-<Version>.exe (Version aus PixelNebula.iss)
echo ========================================
echo.
if not defined PN_NO_PAUSE pause
