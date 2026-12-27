@echo off
setlocal
REM ============================================================================
REM PixelNebula Release-Skript
REM
REM Baut EXE + Setup-Installer, pusht Commits und Tag und erstellt das
REM oeffentliche GitHub-Release mit den Binaerdateien als Assets.
REM
REM Verwendung:   release.bat
REM
REM Voraussetzungen:
REM   - Alle Aenderungen sind committed (saubere Arbeitskopie)
REM   - gh CLI authentifiziert (gh auth login) mit repo-Scope
REM   - Inno Setup 6 installiert (fuer build_setup.bat)
REM   - Remote "origin" zeigt auf das GitHub-Repo
REM
REM Die Version wird zentral aus _version.py gelesen. Vor dem Release:
REM   py tools/sync_version.py        (nach Versionserhoehung in _version.py)
REM Das Skript prueft die Konsistenz aller Versionsstellen und fuehrt vor
REM dem Veroeffentlichen die komplette Test-Suite aus (tests/run_all.py).
REM Release-Notizen: RELEASE_NOTES.md im Projektordner (Vorlage enthalten),
REM sonst wird ein Standardtext verwendet.
REM
REM ACHTUNG: Veroeffentlicht oeffentlich und ist nur schwer rueckgaengig zu
REM machen. Das Skript fragt vor dem Veroeffentlichen explizit nach.
REM ============================================================================

cd /d "%~dp0"

echo ========================================
echo  PixelNebula Release
echo ========================================
echo.

REM --- 0. Voraussetzungen ----------------------------------------------------
where git >nul 2>&1 || (echo FEHLER: git nicht gefunden. & pause & exit /b 1)
where gh >nul 2>&1 || (echo FEHLER: gh CLI nicht gefunden. & pause & exit /b 1)
gh auth status >nul 2>&1 || (echo FEHLER: gh nicht authentifiziert. Bitte zuerst: gh auth login & pause & exit /b 1)
for /f %%a in ('gh repo view --json nameWithOwner -q .nameWithOwner 2^>nul') do set REPO=%%a
if "%REPO%"=="" (echo FEHLER: Kein GitHub-Repo verbunden - Remote origin pruefen. & pause & exit /b 1)

REM --- 1. Version aus _version.py lesen --------------------------------------
set PYTHON=py
"%PYTHON%" --version >nul 2>&1
if errorlevel 1 set PYTHON=python
for /f %%a in ('%PYTHON% -c "import _version; print(_version.__version__)" 2^>nul') do set VERSION=%%a
if "%VERSION%"=="" (echo FEHLER: Version aus _version.py nicht lesbar. & pause & exit /b 1)
echo Version: %VERSION%    Repo: %REPO%

REM --- 2. Saubere Arbeitskopie? ----------------------------------------------
git status --porcelain > "%TEMP%\pn_status.txt"
for %%A in ("%TEMP%\pn_status.txt") do set DIRTY=%%~zA
del "%TEMP%\pn_status.txt"
if not "%DIRTY%"=="0" (
    echo.
    echo FEHLER: Es gibt uncommittete Aenderungen. Bitte zuerst committen:
    echo.
    git status --short
    pause
    exit /b 1
)

REM --- 3. Explizite Bestaetigung ---------------------------------------------
echo.
echo ACHTUNG: Es wird oeffentlich veroeffentlicht:
echo   - Push aller lokalen Commits auf origin/main
echo   - Tag v%VERSION% - muss noch nicht existieren
echo   - GitHub-Release v%VERSION% mit Setup-EXE, portabler EXE, HANDBUCH.md
echo.
set /p CONFIRM=Fortfahren? ^(j/N^): 
if /i not "%CONFIRM%"=="j" (echo Abgebrochen - es wurde nichts veroeffentlicht. & pause & exit /b 1)

REM --- 3b. Versionskonsistenz + Test-Suite -----------------------------------
echo.
echo [0/4] Pruefe Versionskonsistenz...
%PYTHON% tools\sync_version.py --check
if errorlevel 1 (
    echo FEHLER: Versionsstellen sind nicht konsistent.
    echo Bitte zuerst ausfuehren: %PYTHON% tools\sync_version.py
    pause
    exit /b 1
)
echo [0/4] Fuehre Test-Suite aus...
%PYTHON% tests\run_all.py
if errorlevel 1 (
    echo FEHLER: Tests fehlgeschlagen - Release abgebrochen.
    pause
    exit /b 1
)

REM --- 4. Builds (ohne interaktive Pausen) ------------------------------------
set PN_NO_PAUSE=1
echo.
echo [1/4] Baue EXE...
call build_exe.bat
if errorlevel 1 (echo FEHLER beim EXE-Build. & pause & exit /b 1)
echo [2/4] Baue Setup-Installer...
call build_setup.bat
if errorlevel 1 (echo FEHLER beim Setup-Build. & pause & exit /b 1)

REM --- 5. Assets pruefen ------------------------------------------------------
if not exist "dist\PixelNebula-Setup-%VERSION%.exe" (echo FEHLER: dist\PixelNebula-Setup-%VERSION%.exe fehlt. & pause & exit /b 1)
if not exist "dist\PixelNebula.exe" (echo FEHLER: dist\PixelNebula.exe fehlt. & pause & exit /b 1)
if not exist "dist\HANDBUCH.md" (echo FEHLER: dist\HANDBUCH.md fehlt. & pause & exit /b 1)

REM --- 6. Push + Tag ----------------------------------------------------------
echo [3/4] Pushe Commits und Tag v%VERSION%...
git push origin main
if errorlevel 1 (echo FEHLER beim Push. & pause & exit /b 1)
git tag -a "v%VERSION%" -m "PixelNebula %VERSION%"
if errorlevel 1 (echo FEHLER: Tag v%VERSION% existiert bereits oder Tag-Fehler. & pause & exit /b 1)
git push origin "v%VERSION%"
if errorlevel 1 (echo FEHLER beim Tag-Push. & pause & exit /b 1)

REM --- 7. GitHub-Release ------------------------------------------------------
echo [4/4] Erstelle GitHub-Release v%VERSION% - Upload der Assets kann Minuten dauern...
if exist RELEASE_NOTES.md (
    set NOTES=--notes-file RELEASE_NOTES.md
) else (
    set NOTES=--notes "PixelNebula %VERSION%. Details siehe README.md und HANDBUCH.md im Repo."
)
gh release create "v%VERSION%" "dist\PixelNebula-Setup-%VERSION%.exe" "dist\PixelNebula.exe" "dist\HANDBUCH.md" --title "PixelNebula %VERSION%" %NOTES% --verify-tag
if errorlevel 1 (
    echo.
    echo FEHLER beim Release. Existiert das Release v%VERSION% bereits?
    echo Tag und Commits wurden bereits gepusht - Release ggf. manuell nachziehen:
    echo   gh release create v%VERSION% ...
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Release v%VERSION% veroeffentlicht!
echo  https://github.com/%REPO%/releases/tag/v%VERSION%
echo ========================================
pause
