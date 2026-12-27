# PixelNebula - Astrofotografie Stacking & Bildbearbeitung

Ein Open-Source Python-Programm für Windows x64 zum automatischen Stacken und Bearbeiten von Astrofotografien. Moderne Dark-Theme-Oberfläche (CustomTkinter) mit umfangreichem Astro-Werkzeugkasten.

![PixelNebula Icon](assets/PixelNebula_256.png)

**Entwickelt von:** CHFDev - Christian Franke
**Lizenz:** GNU General Public License v3.0 (GPL-3.0)

## Features

### Oberfläche (Version 2.1)
- **Modernes Dark-Theme** auf Basis von CustomTkinter: Sidebar-Navigation, Karten-Layout, Slider mit Live-Wertanzeige
- **Astro-Werkzeugkasten** (Toolbar „Bildbearbeitung"): eigenständiges Fenster mit Live-Vorschau, Histogramm, Ebenen-System, Plate Solving (Astrometrie) und nicht-destruktiver Werkzeugkette (Details unten)
- **Hilfebereich** (Toolbar „Hilfe", auch im Werkzeugkasten): Themen-Dialog mit Schnellstart, Stacking-, Werkzeugkasten-, Ebenen/Masken- und Plate-Solving-Hinweisen, FAQ sowie Lizenzübersicht („Über" öffnet denselben Dialog). Buttons öffnen `HANDBUCH.md` und `THIRD_PARTY_LICENSES.md` (liegen neben der EXE und sind zusätzlich in die EXE eingebettet)
- **Handbuch**: `HANDBUCH.md` — ausführliche deutschsprachige Bedienungsanleitung (Workflow, alle Werkzeuge, Plate Solving, FAQ, Glossar)

### Astro-Werkzeugkasten (Bildbearbeitung)
- **Stretching**: Histogramm/HT-Stretch (Schwarzpunkt/Mittelton/Weißpunkt wie PixInsight) und Arcsinh-Stretch
- **Kurven**: Freiform-Tonwertkurve über Schatten/Mitteltöne/Lichter
- **Hintergrund & Gradienten**: Extraktion per Median, Gauß oder robustem Polynomfit (Sigma-Clipping via astropy), mit Misch-Regler
- **Rauschreduktion**: Non-Local-Means, bilateraler Filter, Multiskalen-Wavelet (Gauß-Pyramide)
- **Deconvolution**: Richardson-Lucy mit Gauß-PSF oder empirischer PSF, die aus den hellsten isolierten Bildsternen geschätzt wird (PSF-Quelle wählbar)
- **Schärfen**: Unsharp Mask mit optionaler Stern-Schutzmaske
- **Lokaler Kontrast**: CLAHE (bei RGB nur auf dem L-Kanal, farbschonend)
- **Stern-Werkzeuge** (photutils): DAOStarFinder-Detektion, FWHM-Messung, weiche Sternmasken, Sterne reduzieren/entfernen (Inpainting)
- **Farbe**: Sättigung, SCNR-Grünreduktion, Hintergrund-Neutralisierung (alles RGB)
- **Photometrische Farbkalibrierung (PCC)** (Toolbar „PCC..."): kalibriert die RGB-Kanäle anhand echter Sternfarben — Sterne werden über die Plate-Solve-WCS dem Gaia-Katalog (BP/RP-Photometrie, Katalog-Format v2) zugeordnet, aus robusten Farb-Fits werden Kanal-Verstärkungen abgeleitet; als eigene, nachträglich regelbare Ebene in die Kette übernehmbar
- **Astro-Filter / Schmalband**: Ha, OIII, SII, NII, Hβ (RGB: Kanal-Transmission simuliert; Graubilder: charakteristische Einfärbung) sowie Paletten als Gradient Map — Hubble-Palette (SHO), HOO-Look, Gold/Sepia, Mondlicht
- **Kanal-Mixer (RGB)**: volle 3×3-Matrix (jeder Ausgangskanal aus R/G/B-Eingängen mischbar, z. B. Kanal-Tausch oder Mono aus einem Kanal), mit Mix-Regler; Graubilder werden automatisch zu RGB
- **Einfärben**: Tint (Luminanz × Farbe), multiplikativer Farbstich oder Duotone-Gradient (Schwarz→Farbe→Weiß); Presets (Ha-Rot, OIII-Türkis u. a.) oder freie RGB-Farbe, mit Stärke-Regler
- **Ebenen-System**: Jeder Bearbeitungsschritt ist eine Ebene in der Ebenenliste (oben = zuletzt angewendet) — pro Ebene: Sichtbarkeit (Auge-Symbol), Deckkraft-Regler (0–100 %, weiche Zumischung des Effekts), Reihenfolge frei verschiebbar (▲/▼), Entfernen und über „Ebene hinzufügen" wieder aufnehmbar; Parameter jeder Ebene nachträglich änderbar. Die Kette wird von unten nach oben gerechnet
- **HDR (Dynamikkompression)**: Multiskalige Stauchung der hellsten Großstrukturen (Prinzip wie HDRMultiscaleTransform) — Himmel, Sterne und Feindetails bleiben exakt erhalten; nach dem Stretch sind schwache Nebel und helle Kerne gleichzeitig sichtbar. Parameter: Stärke, Strukturgröße (px)
- **Automatikmodus** (Toolbar „Automatik"): Ein-Klick-Analyse des Bildes (Himmelsniveau p35, hochfrequentes Rauschen per MAD, Gradienten-Erkennung über Zellmediane, Sternzahl/FWHM, Dynamikumfang) und automatisches Konfigurieren einer passenden Ebenen-Kette mit abgeleiteten Parametern — Gradient-Korrektur, Denoise, HDR und Hintergrund-Neutralisierung (RGB) nur bei Bedarf, Stretch immer; alle Ebenen bleiben danach manuell anpassbar
- **Größe ändern (Resize)**: Vergrößern/Verkleinern des Bildes um 10–400 % mit wählbarer Interpolation (Lanczos, bikubisch, bilinear, nearest); beim Verkleinern aliasfrei (flächenbasierte Interpolation). Letzte Ebene der Kette; bei Größenänderung wird die Deckkraft der Ebene ignoriert (Formwechsel), WCS-Lösung und Manualmaske werden beim Übernehmen automatisch invalidiert
- **Selektive Masken** (Toolbar „Masken..." + pro Farbwerkzeug abschaltbar): Objekte im Bild markieren und die Farbwerkzeuge (Astro-Filter, Kanal-Mixer, Einfärben, Sättigung, SCNR, Neutralisieren, HDR, Kurven) nur **innerhalb** oder **außerhalb** der Auswahl wirken lassen. Drei Masken-Quellen: **Sterne** (automatische Erkennung via DAOStarFinder, Radius/Weichheit einstellbar), **Helligkeit** (weicher Schwellwert mit Smoothstep auf der Luminanz) und **Manuell** (Pinsel/Rechteck direkt auf die Vorschau malen, mit Weichzeichner, Löschen/Invertieren). Rote Masken-Overlay-Vorschau mit Flächenanteil-Anzeige; px-Angaben beziehen sich auf das Vollbild und werden für die Vorschau automatisch herunter skaliert
- **Live-Vorschau** mit Vorher/Nachher-Umschalter und Log-Histogramm; „Übernehmen" backt die Kette in voller Auflösung als neue Basis; Speichern als TIFF/PNG/FITS (auch RGB)
- **Robustheit**: Busy-Guards (Laden/Zurücksetzen/Speichern während laufender Bearbeitung wird abgefangen), ein Generationszähler verwirft Ergebnisse veralteter Worker-Threads (Bildwechsel während Bake/Save/Vorschau), das Queue-Polling überlebt einzelne fehlerhafte Messages, und die Automatik-Analyse läuft im Hintergrund-Thread (UI friert nicht ein)
- **FITS-Import/-Export** via astropy inkl. Header-Erhalt und RGB-FITS
- **FITS-Header-Browser** (Toolbar „FITS-Header..."): Header-Karten aller HDUs einer FITS-Datei ansehen, Werte per Doppelklick bearbeiten und in die Datei zurückschreiben (strukturelle Karten schreibgeschützt)
- **Objekt-Annotationen** (Checkbox „Annotationen" unter der Vorschau): nach dem Plate Solving werden NGC/IC-Objekte aus dem gebündelten OpenNGC-Katalog (14.027 Objekte, CC-BY-SA-4.0) mit Messier-/NGC-Name und Common Name direkt im Bild markiert

### Astrometrie (Plate Solving mit WCS)
- **Plate Solving mit Positions-Hinweis** (Toolbar „Plate Solving..." in der Toolbox): grobe RA/Dec + Bildmaßstab (+ optional Rotation/Epoche/Suchradius) vorgeben — RA/Dec als Dezimalgrad oder sexagesimal (3:47:00, +24:07:12)
- **Lokaler Gaia-DR3-Katalog**: magnitudenbegrenzter Ausschnitt (z. B. Gesamthimmel bis G≈15 ≈ 37 Mio. Sterne, ~0,8 GB; oder Kegelausschnitt), einmalig über das ESA-TAP-Portal ladbar (Dialog „Katalog erstellen") oder **aus XML/VOTable importierbar** (Dialog „Aus XML importieren..." — z. B. Download aus dem Gaia-Archiv-Webinterface; Spalten ra/dec/phot_g_mean_mag/pmra/pmdec werden case-insensitiv erkannt), kompakt als .npz mit räumlichem Bin-Index für schnelle Kegelabfragen gespeichert
- **Eigenbewegungs-Propagation** von der Gaia-Epoche 2016.0 auf das Beobachtungsdatum
- **Solver-Ablauf**: DAOStarFinder-Detektion → Katalog-Kegelabfrage → gnomonische Projektion → RANSAC-Ähnlichkeitstransformation (inkl. Spiegelungs-Zweig für gespiegelte Optik) → WCS-Fit (TAN + SIP-Verzeichnung) via astropy
- **Ergebnis-Anzeige**: Zentrum (RA/Dec), Bildmaßstab, Rotation (PA), RMS-Residuum, zugeordnete Sterne; Plausibilitätsprüfung verwirft Scheinlösungen
- **WCS-FITS-Export**: „WCS für FITS-Export übernehmen" — beim Speichern als FITS (mono oder RGB) wird der WCS-Header inkl. SIP-Koeffizienten mitgeschrieben (Standard-konform, in PixInsight/Siril/astropy lesbar); beim Laden eines neuen Bildes wird eine alte Lösung automatisch invalidiert. **Wird die Bildgeometrie in der Kette geändert (z. B. aktiver Resize), lässt der Speichern-Dialog den WCS-Header weg** (sonst wäre die Astrometrie falsch) und vermerkt das in der Statusmeldung

### Kalibrierung
- **Dark Frames**: Thermisches Rauschen bei langen Belichtungen entfernen
- **Flat Frames**: Vignettierung und Sensor-Staub korrigieren
- **Bias Frames**: Auslese-Rauschen subtrahieren

### RAW Support
- **23 RAW-Formate**: CR2, CR3, NEF, ARW, DNG, ORF, RW2, PEF, RAF u.v.m.
- **Bayer-Debayering**: RGGB, BGGR, GRBG, GBRG Pattern
- **Methoden**: Basic, VNG, Edge-Aware

### Alignment & Stacking
- **Automatisches Alignment**: drei Methoden — `stars` (sternbasierter Abgleich: Subpixel-Sternendetektion, invariante Dreiecks-Deskriptoren, RANSAC + Guided Refinement; korrigiert Translation, Rotation und Skalierung mit beliebigem Zentrum — **empfohlen bei Bildfeldrotation**), `translation` (Phasenkorrelation, nur Verschiebung) und `rotation` (Rotationssuche + Phasenkorrelation um die Bildmitte)
- **Gültigkeitsmasken**: Beim Alignment entstehen durch das Warpen schwarze Ränder; diese werden per Maske beim Stacking ignoriert (keine dunklen Frame-Kanten mehr)
- **Stacking-Methoden**: Mean, Median, Summe, Sigma-Clipping, Winsorized Sigma-Clipping
- **Astro-Stretch nach dem Stacking** (Standard an): Schwarzpunkt automatisch aufs Himmelssniveau (pro Kanal, einstellbar über „Hintergrund-Percentile"), Weißpunkt über „Weißpunkt-Percentile" (Default 99,9), Arcsinh-Kurve — Ergebnis: schwarzer Himmel statt Grauschleier, schwache Nebel sichtbar, helle Kerne komprimiert
- **Qualitäts-Gewichtung**: Frames nach Qualitäts-Score gewichtet stacken
- **Drizzle-Integration**: Auflösungs-Boost (2x/3x) bei Unterabtastung

### Erweiterte Stacking-Modi
- **HDR/Belichtungsreihen**: Frames nach Belichtungszeit gruppieren (Metadaten oder Dateiname) und zu einem HDR-Bild kombinieren
- **Comet-Stacking**: Auf den Kometen statt auf die Sterne alignieren (Median-Subtraction-Tracking), kombiniert mit dem Stern-Stack
- **Mosaik/Panels**: Frames automatisch in Panels gruppieren (Star-Voting), einzeln stacken und per Stern-Matching zusammensetzen

### Bildkorrektur & Nachbearbeitung
- **Cosmetic Correction**: Hot-/Cold-Pixel automatisch erkennen und ersetzen
- **Hintergrund-Extraktion**: Gradienten und Light Pollution entfernen (Median/Gauß)
- **Farbkalibrierung**: Hintergrund-Neutralisierung für RGB-Bilder
- **Stretching**: Arcsinh, Gamma, Histogram, Linear
- **Astro-Werkzeugkasten**: Siehe eigener Abschnitt oben — ersetzt die klassische visuelle Nachbearbeitung (die als Fallback erhalten bleibt)
- **Rauschbericht**: SNR und Rauschreduktion vor/nach dem Stacking (mit sqrt(N)-Vergleich)

### Workflow
- **Projekt-Dateien**: Einstellungen als `.pnb` speichern/laden
- **Blink-Comparator** (Seite „Light Frames"): Frames visuell durchblättern (←/→), schlechte Frames (Wolken, Spuren) mit Leertaste/x ausschließen — ausgeschlossene Frames werden rot markiert, beim Stacking übersprungen und im Projekt gespeichert
- **Autosave & Crash-Recovery**: alle 30 s automatisches Backup nach `%APPDATA%/PixelNebula/autosave.pnb`; beim nächsten Start Wiederherstellungs-Angebot; rotierende Logdatei unter `%APPDATA%/PixelNebula/logs/` mit Crash-Dialog bei unbehandelten Fehlern
- **Batch-Warteschlange**: Mehrere Jobs nacheinander abarbeiten
- **Qualitätsbericht**: Detaillierte Analyse aller Frames
- **Master-Bibliothek**: Master-Bias/Dark/Flat speichern und in späteren Sessions wiederverwenden
- **Fortschritt & Abbruch**: Prozentanzeige mit ETA und Abbruch-Button
- **Multithreading**: Paralleles Laden, Debayering, Kalibrierung und Qualitätsanalyse
- **GPU-Beschleunigung (OpenCL)**: Median- und Sigma-Clip-Stacking auf AMD/NVIDIA/Intel-GPUs (20-100x schneller, mit automatischem CPU-Fallback)
- **Vorschau**: Frame- und Ergebnis-Vorschau direkt in der Anwendung

### Qualitätsbewertung
- **FWHM-Messung**: Full Width at Half Maximum pro Stern
- **Eccentricity**: Rundheit der Sterne (Nachführfehler erkennen)
- **Qualitäts-Score**: Automatische Bewertung (0-100)
- **Filter**: Schwache Bilder automatisch ausschließen

### Workflow
- **Projekt-Dateien**: Einstellungen als `.pnb` speichern/laden
- **Batch-Warteschlange**: Mehrere Jobs nacheinander abarbeiten
- **Qualitätsbericht**: Detaillierte Analyse aller Frames

### Unterstützte Formate
- **Eingabe**: FITS, TIFF, PNG, JPG, BMP, RAW (23 Formate)
- **Ausgabe**: TIFF (16-bit), PNG, FITS

## Installation

### Option 1: Fertige EXE (empfohlen)

Einfach `dist\PixelNebula.exe` starten — keine Python-Installation nötig.
Neben der EXE liegen `HANDBUCH.md` (Bedienungsanleitung), `LICENSE` (GPL v3.0)
und `THIRD_PARTY_LICENSES.md` (Lizenzübersicht aller gebündelten Komponenten);
die Dateien sind zusätzlich in die EXE eingebettet und aus dem Hilfebereich
heraus öffnen.

### Option 2: Aus Quellcode

1. Python 3.9 oder höher installieren (https://www.python.org/downloads/)
2. Abhängigkeiten installieren:

```bash
pip install -r requirements.txt
```

3. Starten:

```bash
python main.py
```

Oder unter Windows: `start.bat` doppelklicken.

## Verwendung

Die Oberfläche ist in 6 Tabs unterteilt:

### 1. Light Frames
Bilder des Himmelsobjekts hinzufügen (FITS, TIFF, RAW, etc.)

### 2. Kalibrierung
Dark-, Flat- und Bias-Frames hinzufügen für die Bildkalibrierung.
Master-Frames können in der **Master-Bibliothek** gespeichert und später
wiedergeladen werden (z. B. bei gleicher Kamera/Temperatur).

**Empfohlener Workflow:**
1. Master-Bias aus Bias-Frames erstellen
2. Master-Dark aus Dark-Frames erstellen (Bias wird automatisch abgezogen)
3. Master-Flat aus Flat-Frames erstellen (Bias + Dark werden abgezogen)
4. Light Frames werden kalibriert: `(Light - Bias - Dark) / Flat`

### 3. Einstellungen
- **Alignment**: Methode wählen — `stars` (Stern-Abgleich, korrigiert Translation + Rotation + Skalierung, **bei Sternspuren/Bogenform empfohlen**), `translation` (nur Verschiebung) oder `rotation` (Winkelsuche um die Bildmitte; „Max. Rotation" begrenzt den Suchwinkel)
- **Stacking**: Methode wählen (Mean, Median, Sum, Sigma-Clip, Winsorized Sigma-Clip)
- **Drizzle**: Auflösungs-Boost aktivieren (Scale 2x empfohlen)
- **RAW/Debayering**: Bayer-Pattern und Methode einstellen
- **Qualitätsfilter**: Min. Score, max. FWHM, min. Sterne
- **Ausgabe**: Format, Stretching, Gamma

### 4. Nachbearbeitung
- **Hintergrund-Extraktion**: Strukturgröße und Methode (Median/Gauß)
- **Farbkalibrierung**: Hintergrund neutralisieren
- **Stretching**: Methode (Arcsinh, Gamma, Histogram, Linear), Stretch-Faktor, Ziel-Hintergrund
- **Vorschau & Berichte**: Frame-Vorschau, Ergebnis-Vorschau, Rauschbericht
- **Visuelle Bildbearbeitung**: Interaktives Fenster (auch über Datei-Menü) mit Live-Vorschau, Reglern, Histogramm und Vorher/Nachher-Vergleich. Bild aus Datei oder direkt das Stacking-Ergebnis laden, bearbeiten und in voller Auflösung speichern (TIFF 16-bit, PNG, FITS)

### 5. Erweitert
- **Qualitäts-Gewichtung**: Frames nach Score gewichtet stacken
- **Cosmetic Correction**: Hot-/Cold-Pixel entfernen (Sigma einstellbar)
- **Performance**: Worker-Threads (Multithreading), Rauschbericht
- **GPU-Beschleunigung**: OpenCL für Median/Sigma-Clip (Device-Anzeige, automatischer CPU-Fallback)
- **HDR**: Belichtungsreihen gruppieren und kombinieren
- **Comet-Stacking**: Kometenposition im ersten Bild auswählen
- **Mosaik**: Automatische Panel-Gruppierung mit einstellbarer Schwelle

### 6. Batch
Mehrere Projekte in einer Warteschlange verarbeiten:
1. Projekt konfigurieren
2. "Aktuelles Projekt hinzufügen" klicken
3. Weitere Projekte hinzufügen
4. "Batch Starten" klicken

### Projekt-Dateien (`.pnb`)
Über das Datei-Menü können Projekte gespeichert und geladen werden.
Alle Einstellungen und Dateilisten werden mitgespeichert.

### Stacking-Methoden

| Methode | Beschreibung | Empfohlen für |
|---------|--------------|---------------|
| **Mean** | Durchschnitt aller Bilder | Allgemeine Rauschreduzierung |
| **Median** | Robust gegen Ausreißer | Satelliten, Flugzeuge im Bild |
| **Sum** | Addition aller Signale | Maximale Signalverstärkung |
| **Sigma-Clipping** | Entfernt statistische Ausreißer | Hochwertige Ergebnisse |
| **Winsorized Sigma-Clipping** | Robuste Variante mit Winsorisierung | Wenige Frames, starke Ausreißer |

## EXE bauen

```bash
build_exe.bat
```

Die fertige EXE liegt dann in `dist\PixelNebula.exe`.

## Setup-Installer erstellen (Inno Setup)

Voraussetzung: [Inno Setup 6](https://jrsoftware.org/isinfo.php) ist installiert
und `dist\PixelNebula.exe` wurde gebaut (`build_exe.bat`).

```bash
build_setup.bat
```

Das Skript kompiliert `PixelNebula.iss` und erzeugt
`dist\PixelNebula-Setup-2.0.0.exe`. Das Setup installiert **pro Benutzer**
(ohne Admin-Rechte) nach `%LocalAppData%\Programs\PixelNebula`, legt
Startmenü-Einträge an (Programm, Handbuch, Deinstallation), optional ein
Desktop-Icon, zeigt die GPL-Lizenzseite und registriert einen vollständigen
Uninstaller. Enthalten sind EXE, `HANDBUCH.md`, `LICENSE` und
`THIRD_PARTY_LICENSES.md`.

## Release veröffentlichen (GitHub)

Voraussetzung: gh CLI authentifiziert (`gh auth login`), alle Änderungen
committet, Version in `PixelNebula.iss` (und ggf. `version_info.txt`,
`gui/help_dialog.py`) erhöht, `RELEASE_NOTES.md` angepasst.

```bash
release.bat
```

Das Skript prüft Voraussetzungen und saubere Arbeitskopie, fragt vor dem
Veröffentlichen explizit nach, baut EXE + Setup frisch, pusht Commits und
Tag `vX.Y.Z` und erstellt das GitHub-Release mit den Assets
(Setup-EXE, portable EXE, `HANDBUCH.md`). Die Build-Skripte laufen dabei
ohne interaktive Pausen (`PN_NO_PAUSE`).

## Icon ändern

Das Icon wird durch `generate_icon.py` generiert:

```bash
python generate_icon.py
```

Die Quelldatei ist `assets/PixelNebula.svg` (Vektor, verlustfrei skalierbar).

## Projektstruktur

```
PixelNebula/
├── main.py              # Einstiegspunkt
├── PixelNebula.spec     # PyInstaller Konfiguration
├── PixelNebula.iss      # Inno-Setup-Skript (Installer)
├── build_exe.bat        # EXE Build-Script
├── build_setup.bat      # Setup Build-Script (Inno Setup)
├── release.bat          # Release-Script (Build, Push, Tag, GitHub-Release)
├── RELEASE_NOTES.md     # Vorlage fuer Release-Notizen
├── start.bat            # Windows Starter
├── generate_icon.py     # Icon Generator
├── version_info.txt     # Windows EXE Metadaten
├── requirements.txt     # Python Abhängigkeiten
├── LICENSE              # GNU GPL v3.0
├── HANDBUCH.md          # Ausführliche Bedienungsanleitung (Deutsch)
├── THIRD_PARTY_LICENSES.md  # Lizenzübersicht aller gebündelten Komponenten (generiert)
├── tools/
│   └── generate_third_party_licenses.py  # Generator für THIRD_PARTY_LICENSES.md
├── assets/
│   ├── PixelNebula.svg  # Icon Quelldatei (Vektor)
│   ├── PixelNebula.ico  # Windows Icon
│   └── PixelNebula_*.png# Icon Vorschauen
├── core/
│   ├── image_loader.py  # Laden von FITS/TIFF/PNG/JPG
│   ├── raw_loader.py    # RAW-Format Support (rawpy)
│   ├── debayer.py       # Bayer-Pattern Debayering
│   ├── calibration.py   # Dark/Flat/Bias Kalibrierung
│   ├── quality.py       # FWHM & Qualitätsbewertung
│   ├── alignment.py     # Sterne-Erkennung und Alignment
│   ├── stacking.py      # Stacking-Algorithmen (inkl. Winsorized Sigma-Clip)
│   ├── drizzle.py       # Drizzle-Integration
│   ├── cosmetic.py      # Hot-/Cold-Pixel-Korrektur
│   ├── postprocessing.py# Stretching, Hintergrund, Farbkalibrierung
│   ├── astro_tools.py   # Astro-Werkzeuge (photutils/astropy: Sterne, Gradienten, Denoise, Deconvolution, CLAHE, Kurven, Stretches, Kanal-Mixer, Astro-Filter, Resize, Masken)
│   ├── catalog.py       # Lokaler Gaia-DR3-Katalog (Bin-Index, Kegelabfrage, Epochenpropagation, TAP-Download)
│   ├── platesolver.py   # Plate Solving mit Positions-Hinweis (RANSAC + WCS-Fit via astropy)
│   ├── pcc.py           # Photometrische Farbkalibrierung (Gaia BP/RP, robuste Farb-Fits)
│   ├── dso_catalog.py   # Gebündelter NGC/IC-Katalog (OpenNGC) fuer Objekt-Annotationen
│   ├── applog.py        # Logging, Benutzerverzeichnis, Crash-Exception-Hooks
│   ├── noise.py         # Rausch-Schätzung & SNR
│   ├── master_library.py# Master-Frame-Bibliothek
│   ├── hdr.py           # Belichtungsreihen (HDR)
│   ├── comet.py         # Comet-Tracking & Stacking
│   ├── mosaic.py        # Mosaik/Panel-Zusammensetzung
│   ├── gpu.py           # OpenCL-Beschleunigung (Median/Sigma-Clip)
│   ├── project.py       # Projekt speichern/laden (.pnb)
│   ├── batch.py         # Batch-Warteschlange
│   └── processor.py     # Hauptprozessor (Workflow)
└── gui/
    ├── main_window.py   # Hauptfenster (CustomTkinter, Dark-Theme, Sidebar)
    ├── astro_toolbox.py # Astro-Werkzeugkasten (Live-Vorschau, Ebenen-System, Automatik, 17 Werkzeuge, selektive Masken)
    ├── mask_dialog.py   # Masken-Dialog (Sterne/Helligkeit/manuell, Overlay-Vorschau)
    ├── help_dialog.py   # Hilfebereich (Themen-Dialog: Schnellstart, FAQ, Lizenzen)
    ├── platesolve_dialog.py  # Plate-Solve-Dialog (Katalog-Verwaltung, Loesung, WCS-Uebernahme)
    ├── blink_dialog.py   # Blink-Comparator (Frames sichten, manuell ausschließen)
    ├── fits_header_dialog.py  # FITS-Header-Browser/Editor
    ├── pcc_dialog.py     # PCC-Analyse-Dialog (photometrische Farbkalibrierung)
    └── postprocessing_window.py  # Klassische visuelle Nachbearbeitung (Fallback)
```

## Tests & CI

- **Test-Suiten**: `tests/` enthält Funktionstests (Core, Stacking, Alignment, Plate Solving, Toolbox, PCC, PSF-Schaetzung, DSO-Annotationen u. a.) sowie GUI-Smoke-Tests
- **Lokal ausfuehren**: `py tests/run_all.py` (Offline-Tests) · `py tests/run_all.py --gui` (zusaetzlich GUI-Smoke-Tests) · `py tests/run_all.py --online` (zusaetzlich Netz-Tests gegen das Gaia-Archiv)
- **CI**: GitHub Actions (`.github/workflows/ci.yml`) prueft bei jedem Push/Pull Request die Versionskonsistenz (`py tools/sync_version.py --check`) und fuehrt die komplette Test-Suite aus
- **Release-Gate**: `release.bat` prueft vor jeder Veroeffentlichung die Versionskonsistenz und laesst die Tests laufen — bei Fehlern bricht das Release ab
- **Zentrale Version**: `_version.py` ist die einzige Versionsquelle; `py tools/sync_version.py` synchronisiert `PixelNebula.iss` und `version_info.txt`

## Technische Details

- **Sprache**: Python 3.9+
- **GUI**: CustomTkinter (Dark-Theme) auf tkinter-Basis
- **Bildverarbeitung**: OpenCV, NumPy, scikit-image
- **Astro-Bibliotheken**: astropy (FITS, Sigma-Clipping-Statistiken), photutils (DAOStarFinder-Sternendetektion)
- **FITS-Support**: astropy
- **RAW-Support**: rawpy (LibRaw)
- **Plattform**: Windows x64 (auch Linux/macOS kompatibel)

## Lizenz

Dieses Projekt ist Open-Source-Software unter der **GNU General Public License v3.0**.

```
PixelNebula - Astrofotografie Stacking
Copyright (C) 2025  CHFDev - Christian Franke

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
```

Der vollständige Lizenztext befindet sich in der Datei [LICENSE](LICENSE).

### Drittkomponenten (Third-Party-Lizenzen)

PixelNebula bündelt zahlreiche Open-Source-Komponenten (u. a. NumPy, OpenCV,
astropy, photutils, scikit-image, SciPy, CustomTkinter, rawpy/LibRaw,
astroquery, Pillow) — überwiegend unter BSD-3-Clause, MIT und Apache-2.0
(certifi: MPL-2.0; LibRaw in rawpy: LGPL-2.1-or-later/CDDL-1.0; PyInstaller
nur als Build-Werkzeug mit Bootloader-Ausnahme). Die vollständige Übersicht
mit Versionen, Lizenzen, Autoren und Projektseiten steht in
[**THIRD_PARTY_LICENSES.md**](THIRD_PARTY_LICENSES.md). Die Datei wird bei
Abhängigkeitsänderungen mit `py tools/generate_third_party_licenses.py`
neu generiert und ist zusätzlich in die EXE eingebettet.

### Was das bedeutet:

- **Frei verwenden** — für private und kommerzielle Zwecke
- **Frei verändern** — der Quellcode darf angepasst werden
- **Frei weitergeben** — Kopien dürfen verteilt werden
- **Copyleft** — abgeleitete Werke müssen ebenfalls unter GPL stehen

## Autor

**CHFDev - Christian Franke**

Entwickelt als Open-Source-Projekt für die Astrofotografie-Community.
