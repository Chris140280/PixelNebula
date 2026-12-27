"""
Hilfebereich fuer PixelNebula (Help-Dialog).

Themenübersicht mit Kurzanleitung, Workflow-Hinweisen, FAQ und
Lizenzinformationen. Das ausfuehrliche Handbuch liegt als HANDBUCH.md
neben der EXE bzw. im Projektordner und laesst sich aus dem Dialog
heraus oeffnen.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import os
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk

# Version kommt zentral aus _version.py (einzige Quelle, siehe tools/sync_version.py)
try:
    from _version import __version__ as APP_VERSION
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _version import __version__ as APP_VERSION
APP_AUTHOR = "CHFDev - Christian Franke"

# (Schluessel, Titel, Inhalt) — Reihenfolge = Anzeige im Dialog
HELP_TOPICS = [
    ("schnellstart", "Schnellstart", """SCHNELLSTART — in 5 Schritten zum Summenbild

1. Light Frames hinzufügen
   Seite "Light Frames": Ihre Himmelsaufnahmen hinzufügen
   (FITS, TIFF, PNG, JPG oder RAW: CR2, NEF, ARW, DNG ...).

2. Kalibrierung (optional, aber empfohlen)
   Seite "Kalibrierung": Bias-, Dark- und Flat-Frames hinzufügen.
   Reihenfolge: Master-Bias → Master-Dark → Master-Flat.
   Kalibrierung: (Light − Bias − Dark) / Flat.

3. Einstellungen prüfen
   Seite "Einstellungen": Alignment "stars" (Standard, korrigiert auch
   Rotation), Stacking-Methode "Sigma-Clipping", Astro-Stretch an.

4. Stacking starten
   Toolbar "Stacking starten". Fortschritt mit ETA, Abbruch möglich.

5. Bildbearbeitung
   Toolbar "Bildbearbeitung" → "Ergebnis laden" → Bearbeiten
   (oder direkt "Automatik" klicken) → "Speichern...".

Tipp: Je mehr gute Einzelbilder, desto rauschärmer das Ergebnis
(54 Bilder ≈ 7× weniger Rauschen als 1 Bild)."""),

    ("stacking", "Stacking & Kalibrierung", """STACKING & KALIBRIERUNG

Alignment-Methoden (Seite "Einstellungen"):
- stars:       Sternabgleich, korrigiert Translation + Rotation +
               Skalierung. STANDARD — besonders bei Bildfeldrotation.
- translation: Nur Verschiebung (Phasenkorrelation).
- rotation:    Rotationssuche um die Bildmitte ("Max. Rotation"
               begrenzt den Suchwinkel).
Schwarze Ränder durch das Ausrichten werden über Gültigkeitsmasken
beim Stacking automatisch ignoriert.

Stacking-Methoden:
- Mean:     Durchschnitt (allgemeine Rauschreduzierung)
- Median:   robust gegen Satelliten/Flugzeuge
- Sum:      Addition (maximale Signalverstärkung)
- Sigma-Clip: entfernt statistische Ausreißer (Standard)
- Winsorized Sigma-Clip: robuste Variante für wenige Frames

Weiteres:
- Drizzle: Auflösungs-Boost 2x/3x bei Unterabtastung
- Qualitätsfilter: schwache Frames automatisch ausschließen
  (Min. Score, max. FWHM, min. Sterne)
- Astro-Stretch nach dem Stacking (Standard an): schwarzer Himmel
  statt Grauschleier; Schwarzpunkt über "Hintergrund-Percentile"
- Erweitert: GPU-Beschleunigung (OpenCL), HDR-Belichtungsreihen,
  Comet-Stacking, Mosaik/Panels, Qualitäts-Gewichtung,
  Cosmetic Correction (Hotpixel)
- Batch: mehrere Projekte nacheinander abarbeiten
- Projekte als .pnb speichern/laden (Toolbar)"""),

    ("werkzeugkasten", "Bildbearbeitung (Werkzeugkasten)", """BILDBEARBEITUNG — DER ASTRO-WERKZEUGKASTEN

Öffnen über Toolbar "Bildbearbeitung". Bildquelle: "Ergebnis laden"
(letztes Stacking) oder "Bild laden..." (Datei).

Die 17 Werkzeuge (Ebenen, von unten nach oben gerechnet):
1  Hintergrund/Gradienten   10 Farbsättigung (RGB)
2  Rauschreduktion          11 SCNR Grünreduktion (RGB)
3  Deconvolution (RL)       12 Hintergrund neutralisieren (RGB)
4  Schärfen (Unsharp)       13 HDR (Dynamikkompression)
5  Lokaler Kontrast (CLAHE) 14 Kurven
6  Sterne reduzieren        15 Stretch (Histogramm/HT)
7  Astro-Filter/Schmalband  16 Stretch (Arcsinh)
8  Kanal-Mixer (RGB)        17 Größe ändern (Resize, 10–400 %)
9  Einfärben (Farbe)

Werkzeuggruppen:
- Astro-Filter: Ha/OIII/SII/NII/Hβ + Paletten (Hubble/SHO, HOO,
  Gold, Mondlicht) — Graubilder werden eingefärbt.
- Automatik (Toolbar): Ein-Klick-Analyse konfiguriert eine passende
  Ebenen-Kette (Gradient/Denoise/HDR/Neutralisieren nur bei Bedarf,
  Stretch immer). Danach manuell anpassbar.
- HDR: staucht nur helle Großstrukturen — Sterne und Details bleiben
  erhalten; danach Stretch → schwache Nebel UND helle Kerne sichtbar.
- Resize: skaliert 10–400 % (Lanczos/bikubisch/bilinear/nearest),
  beim Verkleinern aliasfrei. Letzte Ebene; Deckkraft wird bei
  Größenänderung ignoriert.

"Übernehmen" rechnet die Kette in voller Auflösung als neue Basis.
"Speichern...": TIFF 16-bit, PNG oder FITS (optional mit WCS)."""),

    ("ebenen_masken", "Ebenen & selektive Masken", """EBENEN-SYSTEM

Jeder Bearbeitungsschritt ist eine Ebene (nicht-destruktiv):
- Auge-Checkbox: Ebene ein-/ausblenden
- Deckkraft 0–100 %: Stärke der Zumischung
- ▲/▼: Reihenfolge frei verschieben
- Entfernen / "Ebene hinzufügen...": aus dem Stack nehmen/wiederholen
- Parameter jeder Ebene jederzeit nachträglich änderbar;
  Änderungen erscheinen in der Live-Vorschau

SELEKTIVE MASKEN (Toolbar "Masken...")

Farbwerkzeuge (Astro-Filter, Kanal-Mixer, Einfärben, Sättigung, SCNR,
Neutralisieren, HDR, Kurven) können nur INNERHALB oder AUSSERHALB
einer Auswahl wirken (Optionen: Maske anwenden / Quelle / invertieren).

Drei Masken-Quellen (rote Overlay-Vorschau im Dialog):
1. Sterne:     automatische Sterndetektion, Radius einstellbar.
               Beispiel: Nebel einfärben, Sterne bleiben weiß.
2. Helligkeit: weicher Schwellwert auf der Luminanz.
               Beispiel: nur helle Kerne oder nur schwache Nebel.
3. Manuell:    Pinsel/Rechteck auf die Vorschau malen
               (Weichzeichner, Löschen, Invertieren).

Pixel-Angaben beziehen sich aufs Vollbild und werden für die
Vorschau automatisch skaliert — Vorschau und Ergebnis stimmen überein."""),

    ("platesolving", "Plate Solving (Astrometrie)", """PLATE SOLVING — HIMMELSPOSITION INS BILD

Bestimmt RA/Dec, Bildmaßstab und Rotation und speichert sie als WCS
im FITS-Header (lesbar in PixInsight, Siril, astropy, Aladin).

Vorgehen (Werkzeugkasten → "Plate Solving..."):
1. Gaia-Katalog bereitstellen (einmalig):
   - "Katalog erstellen": Download über das ESA-TAP-Portal
     (Kegelausschnitt oder Gesamthimmel bis G≈15, ~0,8 GB).
     Internet nötig; bei Fehler 503 später erneut versuchen.
   - "Aus XML importieren...": XML/VOTable aus dem Gaia-Archiv-
     Webinterface importieren (Spalten ra/dec/phot_g_mean_mag/
     pmra/pmdec werden erkannt).
   Format: kompakte .npz-Datei mit räumlichem Bin-Index.
2. Grobe RA/Dec des Bildzentrums eingeben — dezimal (83.63, 22.01)
   oder sexagesimal (5:34:30, +22:00:45) — plus groben Maßstab.
3. "Lösen": Sterndetektion → Katalogabfrage → RANSAC → WCS-Fit.
   Ergebnis prüfen (RMS unter ~1" ist gut).
4. "WCS für FITS-Export übernehmen" → als FITS speichern.

Hinweise:
- Eigenbewegung der Sterne wird von Epoche 2016.0 propagiert.
- Neues Bild / Resize invalidiert eine bestehende Lösung automatisch.
- Bei geänderter Bildgeometrie (Resize in der Kette) wird beim
  Speichern kein WCS mitgeschrieben (Statusmeldung weist darauf hin).
- Blind Solving (ohne Positions-Hinweis) ist nicht implementiert."""),

    ("faq", "FAQ & Problemlösung", """HÄUFIGE FRAGEN

Ergebnis zu hell / gräulich?
→ Astro-Stretch prüfen (Einstellungen), im Werkzeugkasten "Automatik"
  oder Stretch-Werkzeug: Schwarzpunkt unter das Himmelsniveau.

Alignment schlägt fehl?
→ Methode "stars" verwenden, Qualitätsfilter lockern (min. Sterne),
  bei wenigen Frames "translation" probieren.

Gaia-Download mit Fehler 503?
→ ESA-Archiv überlastet: später erneut versuchen oder XML/VOTable
  aus dem Webinterface importieren.

GPU wird nicht erkannt?
→ Automatischer CPU-Fallback (langsamer, korrekt). Für GPU:
  OpenCL-Treiber installieren (AMD/NVIDIA/Intel) und neu starten.

EXE startet nicht / SmartScreen warnt?
→ EXE ist nicht signiert: "Weitere Informationen" → "Trotzdem
  ausführen". Bei Antivirus-Warnung: Ausnahme für den dist-Ordner
  oder selbst bauen (build_exe.bat).

Vorschau träge?
→ Vorschau rechnet auf max. 820 px; bei vielen aktiven Ebenen kurz
  warten. "Übernehmen" rechnet in voller Auflösung.

Bedienung während der Bearbeitung blockiert?
→ Absichtlicher Schutz: Laden/Zurücksetzen/Speichern ist während
  laufender Berechnungen gesperrt (Statusmeldung). Kurze warten."""),

    ("ueber", "Über & Lizenzen", f"""ÜBER PIXELNEBULA

PixelNebula — Astrofotografie Stacking & Bildbearbeitung
Version {APP_VERSION}
Entwickelt von: {APP_AUTHOR}

Open-Source-Programm zum Stacken und Bearbeiten von
Astrofotografien: Kalibrierung (Dark/Flat/Bias), RAW-Support,
sternbasiertes Alignment, Sigma-Clip-Stacking, Drizzle, GPU-
Beschleunigung (OpenCL), Astro-Werkzeugkasten mit 17 Werkzeugen,
Ebenen-System, selektive Masken, Automatik, HDR, Plate Solving
mit Gaia-DR3 und WCS-Export.

LIZENZ
PixelNebula steht unter der GNU General Public License v3.0:
frei verwenden, verändern und weitergeben — abgeleitete Werke
müssen ebenfalls unter der GPL stehen.
Volltext: Datei LICENSE (neben der EXE / im Projektordner).
https://www.gnu.org/licenses/gpl-3.0.html

DRITTKOMPONENTEN
Das Programm bündelt Open-Source-Komponenten (u. a. NumPy, OpenCV,
astropy, photutils, scikit-image, SciPy, CustomTkinter, rawpy/LibRaw,
astroquery, Pillow) unter überwiegend BSD-3-Clause, MIT und
Apache-2.0 (certifi: MPL-2.0; LibRaw: LGPL-2.1/CDDL-1.0).
Vollständige Übersicht: Datei THIRD_PARTY_LICENSES.md.

DOKUMENTATION
Ausführliches Handbuch: Datei HANDBUCH.md (Button unten öffnet es)."""),
]


def find_project_file(name: str):
    """Sucht eine Projektdatesi: im PyInstaller-Entpackverzeichnis,
    neben der EXE (frozen), im Arbeitsverzeichnis oder im Projektordner.
    Gibt Pfad oder None zurueck."""
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / name)
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / name)
    candidates.append(Path.cwd() / name)
    candidates.append(Path(__file__).resolve().parent.parent / name)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


class HelpDialog:
    """Hilfebereich mit Themenliste links und Inhalt rechts."""

    def __init__(self, master, initial_topic: str = "schnellstart"):
        self.window = ctk.CTkToplevel(master)
        self.window.title("PixelNebula — Hilfe")
        self.window.geometry("1000x700")
        self.window.minsize(760, 520)

        self.window.grid_columnconfigure(1, weight=1)
        self.window.grid_rowconfigure(0, weight=1)

        # Linke Themenliste
        left = ctk.CTkFrame(self.window, width=230, corner_radius=0)
        left.grid(row=0, column=0, sticky="nsw")
        left.grid_propagate(False)
        ctk.CTkLabel(left, text="Hilfe-Themen",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=14, pady=(14, 8))

        self._topic_buttons = {}
        self._topics = {key: (title, text) for key, title, text in HELP_TOPICS}
        for key, title, _text in HELP_TOPICS:
            btn = ctk.CTkButton(
                left, text=title, anchor="w", height=32,
                fg_color="transparent", hover_color="#3a3a3a",
                text_color="#e8e8e8",
                command=lambda k=key: self._select_topic(k))
            btn.pack(fill="x", padx=8, pady=2)
            self._topic_buttons[key] = btn

        # Rechter Inhalt
        right = ctk.CTkFrame(self.window, corner_radius=0, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 10), pady=(10, 0))
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)

        self.textbox = ctk.CTkTextbox(
            right, wrap="word", font=ctk.CTkFont(family="Consolas", size=13),
            fg_color="#161616", text_color="#e8e8e8")
        self.textbox.grid(row=0, column=0, sticky="nsew")

        # Untere Buttonzeile
        bottom = ctk.CTkFrame(self.window, fg_color="transparent")
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew",
                    padx=10, pady=10)
        ctk.CTkButton(bottom, text="Handbuch öffnen (HANDBUCH.md)",
                      width=230, command=self._open_handbuch).pack(side="left", padx=3)
        ctk.CTkButton(bottom, text="Third-Party-Lizenzen",
                      width=170, command=self._open_licenses).pack(side="left", padx=3)
        ctk.CTkButton(bottom, text="Schließen", width=110,
                      command=self.window.destroy).pack(side="right", padx=3)

        self._selected = None
        self._select_topic(initial_topic if initial_topic in self._topics
                           else "schnellstart")

    def _select_topic(self, key: str):
        self._selected = key
        for k, btn in self._topic_buttons.items():
            if k == key:
                btn.configure(fg_color="#1f6aa5", hover_color="#1f6aa5")
            else:
                btn.configure(fg_color="transparent", hover_color="#3a3a3a")
        title, text = self._topics[key]
        self.textbox.configure(state="normal")
        self.textbox.delete("0.0", "end")
        self.textbox.insert("0.0", text)
        self.textbox.configure(state="disabled")

    def _open_file(self, name: str, description: str):
        path = find_project_file(name)
        if path is None:
            messagebox.showinfo(
                "Datei nicht gefunden",
                f"{description} ({name}) wurde nicht gefunden.\n\n"
                "Erwartet wird die Datei neben der PixelNebula.exe "
                "bzw. im Projektordner.")
            return
        try:
            os.startfile(str(path))  # Windows: mit Standard-Anwendung oeffnen
        except Exception as e:
            messagebox.showinfo("Öffnen fehlgeschlagen",
                                f"{name} liegt unter:\n{path}\n\n({e})")

    def _open_handbuch(self):
        self._open_file("HANDBUCH.md", "Das Handbuch")

    def _open_licenses(self):
        self._open_file("THIRD_PARTY_LICENSES.md",
                        "Die Third-Party-Lizenzübersicht")
