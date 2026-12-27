<!--
Release-Notizen für das nächste Release.
Vor jedem Release diese Datei anpassen (release.bat verwendet sie automatisch
als --notes-file). Die Version steht zentral in _version.py
(nach Änderung: py tools/sync_version.py ausführen).
-->

## PixelNebula 2.1.0

Werkzeugkasten-Erweiterungen, photometrische Farbkalibrierung und
Projekt-Infrastruktur (Tests, CI, Autosave).

### Highlights
- **Photometrische Farbkalibrierung (PCC)**: RGB-Kalibrierung anhand echter
  Sternfarben — Plate-Solve-WCS + Gaia-BP/RP-Photometrie (Katalog-Format v2),
  robuste Farb-Fits, als regelbare Ebene in der Werkzeugkette
- **Empirische PSF**: Richardson-Lucy-Deconvolution jetzt wahlweise mit aus
  den Bildsternen geschätzter PSF statt nur Gauß-Annahme
- **Objekt-Annotationen**: nach dem Plate Solving werden NGC/IC-Objekte aus
  dem gebündelten OpenNGC-Katalog (14.027 Objekte) mit Name im Bild markiert
- **Blink-Comparator**: Light Frames visuell sichten und schlechte Frames
  manuell vom Stacking ausschließen (im Projekt gespeichert)
- **FITS-Header-Browser**: Header-Karten ansehen und bearbeiten
- **Autosave & Crash-Recovery**: automatisches Backup alle 30 s mit
  Wiederherstellungs-Angebot beim nächsten Start; rotierende Logdatei mit
  Crash-Dialog
- **Projekt-Infrastruktur**: Test-Suiten im Repo (`tests/`, 31 Suiten),
  GitHub-Actions-CI, zentrales Versionsmanagement (`_version.py` +
  `tools/sync_version.py`), Test-Gate in `release.bat`

### Installation
- **Empfohlen**: `PixelNebula-Setup-2.1.0.exe` — Installationsassistent (deutsch), pro Benutzer, inkl. Deinstaller
- **Portable**: `PixelNebula.exe` direkt starten
- **Handbuch**: `HANDBUCH.md` (auch im Programm über „Hilfe“ öffnbar)

### Hinweise
- Gaia-Kataloge im alten Format (v1, ohne BP/RP) funktionieren weiterhin für
  das Plate Solving; für PCC bitte neu erstellen/importieren.
- Neuer gebündelter Datenkatalog: OpenNGC (CC-BY-SA-4.0, Details in
  `THIRD_PARTY_LICENSES.md`).

### Lizenz
GNU General Public License v3.0. Drittkomponenten: `THIRD_PARTY_LICENSES.md` im Repo.
