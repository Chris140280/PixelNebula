# PixelNebula — Handbuch

**Astrofotografie Stacking & Bildbearbeitung für Windows x64**
Version 2.0 · Stand: Dezember 2026
Entwickelt von CHFDev – Christian Franke · Lizenz: GNU GPL v3.0

Dieses Handbuch erklärt die Bedienung von PixelNebula Schritt für Schritt —
vom ersten Stacking bis zur fertigen Astrofotografie mit Plate Solving.

---

## 1. Einführung

PixelNebula ist ein Open-Source-Programm zum **Stacken** (Übereinanderlegen)
von Astrofotografie-Aufnahmen und zur anschließenden **Bildbearbeitung**.
Es richtet sich an Amateur-Astronomen, die aus vielen Einzelbelichtungen
eines Himmelsobjekts ein rauscharmes, detailreiches Summenbild erzeugen
möchten — ohne teure kommerzielle Software.

**Was PixelNebula kann (Überblick):**
- Kalibrierung mit Dark-/Flat-/Bias-Frames (inkl. Master-Bibliothek)
- RAW-Unterstützung für 23 Kamerformate mit Bayer-Debayering
- Automatisches Alignment (Translation, Rotation, Skalierung)
- Stacking nach Mean/Median/Sigma-Clip/Winsorized Sigma-Clip, Drizzle
- GPU-Beschleunigung (OpenCL) für AMD/NVIDIA/Intel
- Umfangreicher Astro-Werkzeugkasten mit 17 Werkzeugen, Ebenen-System,
  selektiven Masken, Automatikmodus und HDR
- Plate Solving (Astrometrie) mit lokalem Gaia-DR3-Katalog und WCS-Export
- HDR-Belichtungsreihen, Comet-Stacking, Mosaik/Panels, Batch-Verarbeitung

**Systemanforderungen:**
- Windows 10/11, 64-bit
- 8 GB RAM empfohlen (16 GB bei großen Bildformaten)
- Für die GPU-Beschleunigung: OpenCL-fähige Grafikkarte mit aktuellem Treiber
- Internet nur für den optionalen Gaia-Katalog-Download und Plate Solving

---

## 2. Installation und erster Start

### Option A: Setup-Installer (empfohlen für die Weitergabe)
1. `PixelNebula-Setup-2.0.0.exe` doppelklicken.
2. Dem Assistenten folgen (Lizenzseite akzeptieren, Zielordner bestätigen).
3. Die Installation erfolgt **pro Benutzer ohne Admin-Rechte** nach
   `%LocalAppData%\Programs\PixelNebula`.
4. Start über das Startmenü (Ordner „PixelNebula") oder — falls angehakt —
   das Desktop-Icon. Handbuch und Lizenzdateien werden mitinstalliert.
5. Deinstallation jederzeit über **Einstellungen → Apps** oder den Eintrag
   „PixelNebula deinstallieren" im Startmenü.

### Option B: Fertige EXE ohne Installation
1. Den Ordner `dist` auf den Rechner kopieren.
2. `PixelNebula.exe` doppelklicken — keine Python-Installation nötig.
3. Beim ersten Start kann Windows SmartScreen eine Warnung anzeigen
   (die EXE ist nicht signiert): „Weitere Informationen" → „Trotzdem ausführen".

### Option C: Aus dem Quellcode
1. Python 3.9 oder neuer installieren (https://www.python.org/downloads/).
2. Im Projektordner: `pip install -r requirements.txt`
3. Start mit `python main.py` oder Doppelklick auf `start.bat`.

### Mitgelieferte Dateien (liegen neben der EXE)
| Datei | Inhalt |
|---|---|
| `PixelNebula.exe` | Das Programm |
| `HANDBUCH.md` | Dieses Handbuch |
| `LICENSE` | GPL-v3-Lizenztext von PixelNebula |
| `THIRD_PARTY_LICENSES.md` | Übersicht aller gebündelten Open-Source-Komponenten mit Lizenzen |

---

## 3. Der typische Workflow

```
Light-Frames hinzufügen          (Seite „Light Frames")
        ↓
Kalibrierframes hinzufügen       (Seite „Kalibrierung": Bias → Dark → Flat)
        ↓
Einstellungen prüfen             (Seite „Einstellungen": Alignment, Stacking, Ausgabe)
        ↓
Optional: Qualität analysieren   (Toolbar „Qualität analysieren")
        ↓
Stacking starten                 (Toolbar „Stacking starten")
        ↓
Bildbearbeitung                  (Toolbar „Bildbearbeitung" → Werkzeugkasten)
        ↓
Speichern                        (TIFF 16-bit / PNG / FITS, optional mit WCS)
```

**Goldene Regel:** Je mehr (gute) Einzelbilder, desto rauschärmer das
Ergebnis. Das Rauschen sinkt mit der Wurzel aus der Bildanzahl
(54 Bilder ≈ 7,3× weniger Rauschen als 1 Bild).

---

## 4. Das Hauptfenster im Detail

### 4.1 Toolbar
| Button | Funktion |
|---|---|
| Neu / Öffnen / Speichern / Speichern als | Projekt-Dateien (`.pnb`) verwalten |
| **Stacking starten** | Startet die Verarbeitung aller hinzugefügten Frames |
| Qualität analysieren | Erstellt einen Qualitätsbericht aller Light-Frames (FWHM, Sternrundheit, Score) |
| **Bildbearbeitung** | Öffnet den Astro-Werkzeugkasten (Kapitel 5) |
| Hilfe | Öffnet den Hilfebereich (Kurzanleitung, FAQ, Lizenzen) |
| Über | Versions- und Lizenzinformationen |

### 4.2 Seite „Light Frames"
Hier werden die eigentlichen Himmelsaufnahmen hinzugefügt
(FITS, TIFF, PNG, JPG, BMP oder RAW: CR2, CR3, NEF, ARW, DNG u. v. m.).
Die Anzahl wird angezeigt; per Rechtsklick/Löschen lassen sich einzelne
Dateien wieder entfernen.

**Blink-Comparator** (Button unter der Dateiliste): Blättert mit ←/→
(oder den Buttons) durch alle Light Frames in großer Ansicht. Mit
Leertaste/x oder dem Button schließen Sie schlechte Frames (Wolken,
Flugzeugspuren, Nachführfehler) aus — sie werden in der Liste rot
markiert, beim Stacking übersprungen und im Projekt gespeichert.
Die Anzahl ausgeschlossener Frames steht in der Info-Zeile.

### 4.3 Seite „Kalibrierung"
Dark-, Flat- und Bias-Frames hinzufügen. **Empfohlener Workflow:**
1. **Master-Bias** aus den Bias-Frames erstellen
2. **Master-Dark** aus den Dark-Frames erstellen (Bias wird automatisch abgezogen)
3. **Master-Flat** aus den Flat-Frames erstellen (Bias + Dark werden abgezogen)
4. Die Light-Frames werden dann kalibriert nach: `(Light − Bias − Dark) / Flat`

Master-Frames können in der **Master-Bibliothek** gespeichert und in
späteren Sessions wiederverwendet werden (gleiche Kamera/Temperatur).

- **Dark Frames** entfernen thermisches Rauschen und Hotpixel (bei langen Belichtungen wichtig)
- **Flat Frames** korrigieren Vignettierung und Staubeffekte
- **Bias Frames** subtrahieren das Ausleserauschen

### 4.4 Seite „Einstellungen"
**Alignment** — wie die Einzelbilder aufeinander ausgerichtet werden:

| Methode | Was sie korrigiert | Empfohlen für |
|---|---|---|
| `stars` | Translation + Rotation + Skalierung (Sternabgleich mit RANSAC) | **Standard** — besonders bei Bildfeldrotation/Sternspuren |
| `translation` | Nur Verschiebung (Phasenkorrelation) | Feststehende Kamera, nur Tracking-Fehler |
| `rotation` | Rotationssuche + Phasenkorrelation um die Bildmitte | Bekannter Rotationwinkel („Max. Rotation" begrenzt die Suche) |

Beim Alignment entstehende schwarze Bildränder werden über
**Gültigkeitsmasken** beim Stacking automatisch ignoriert.

**Stacking-Methoden:**

| Methode | Beschreibung | Empfohlen für |
|---|---|---|
| Mean | Durchschnitt aller Bilder | Allgemeine Rauschreduzierung |
| Median | Robust gegen Ausreißer | Satelliten/Flugzeuge im Bild |
| Sum | Addition aller Signale | Maximale Signalverstärkung |
| Sigma-Clipping | Entfernt statistische Ausreißer | Hochwertige Ergebnisse (Standard) |
| Winsorized Sigma-Clip | Robuste Variante mit Winsorisierung | Wenige Frames, starke Ausreißer |

**Weitere Einstellungen:**
- **Drizzle**: Auflösungs-Boost (2×/3×) bei unterabtasteten Aufnahmen
- **RAW/Debayering**: Bayer-Pattern (RGGB/BGGR/GRBG/GBRG) und Methode (Basic/VNG/Edge-Aware)
- **Qualitätsfilter**: Min. Score, max. FWHM, min. Sterne — schwache Frames werden automatisch ausgeschlossen
- **Ausgabe**: Format, Stretching (Astro-Stretch ist standardmäßig an: schwarzer Himmel statt Grauschleier), Gamma

### 4.5 Seite „Nachbearbeitung"
Klassische Nachbearbeitung direkt nach dem Stacking: Hintergrund-Extraktion
(Median/Gauß), Farbkalibrierung (Hintergrund neutralisieren), Stretching
(Arcsinh/Gamma/Histogram/Linear), Frame-/Ergebnis-Vorschau und Rauschbericht.
Für die eigentliche Bildbearbeitung ist der **Werkzeugkasten** (Kapitel 5)
die moderne Oberfläche; diese Seite bleibt als Fallback erhalten.

### 4.6 Seite „Erweitert"
- **Qualitäts-Gewichtung**: Frames werden nach ihrem Score gewichtet gestackt
- **Cosmetic Correction**: Hot-/Cold-Pixel automatisch erkennen und ersetzen
- **GPU-Beschleunigung (OpenCL)**: Median-/Sigma-Clip-Stacking auf der Grafikkarte
  (20–100× schneller; automatischer CPU-Fallback, wenn keine GPU gefunden wird)
- **HDR**: Belichtungsreihen (z. B. 30 s/60 s/120 s) gruppieren und kombinieren
- **Comet-Stacking**: Auf den Kometen statt auf die Sterne alignieren
- **Mosaik**: Frames automatisch in Panels gruppieren und zusammensetzen

### 4.7 Seite „Batch"
Mehrere Projekte nacheinander abarbeiten: Projekt konfigurieren →
„Aktuelles Projekt hinzufügen" → weitere Projekte → „Batch starten".

### 4.8 Projekt-Dateien (`.pnb`)
Über die Toolbar lassen sich alle Einstellungen und Dateilisten als
Projekt speichern und später wieder laden. Enthalten sind auch die im
Blink-Comparator ausgeschlossenen Frames.

**Autosave & Logging:** Alle 30 Sekunden wird bei Änderungen ein
automatisches Backup nach `%APPDATA%\PixelNebula\autosave.pnb`
geschrieben; nach einem Absturz bietet der nächste Start die
Wiederherstellung an. Nach erfolgreichem Speichern oder sauberem
Beenden wird das Backup gelöscht. Eine rotierende Logdatei liegt unter
`%APPDATA%\PixelNebula\logs\pixelnebula.log` — bei Fehlerdialogen bitte
diese Datei dem Bugreport beilegen.

---

## 5. Der Astro-Werkzeugkasten (Bildbearbeitung)

Öffnen über den Toolbar-Button **„Bildbearbeitung"**. Das Fenster hat vier Bereiche:

```
┌─ Toolbar: Bild laden | Ergebnis laden | Zurücksetzen | Übernehmen |
│           Speichern | Plate Solving | Automatik | Masken ... ─────────┐
├──────────────┬──────────────────────────────┬─────────────────────────┤
│ Ebenenliste  │  Live-Vorschau               │ Parameter des           │
│ (links)      │  + Histogramm                │ gewählten Werkzeugs     │
│ Auge = Sicht │  + Vorher/Nachher-Umschalter │ (rechts)                │
│ Deckkraft %  │                              │                         │
│ ▲/▼/Entfernen│                              │                         │
└──────────────┴──────────────────────────────┴─────────────────────────┘
```

**Bildquelle:** „Ergebnis laden" übernimmt das letzte Stacking-Ergebnis,
„Bild laden..." öffnet eine Datei (FITS/TIFF/PNG/JPG).

### 5.1 Das Ebenen-System
Jeder Bearbeitungsschritt ist eine **Ebene** — nicht-destruktiv:
- **Auge-Checkbox**: Ebene ein-/ausblenden
- **Deckkraft** (0–100 %): wie stark der Effekt zugemischt wird
- **▲/▼**: Reihenfolge frei verschieben (die Kette rechnet von unten nach oben)
- **Entfernen** / „Ebene hinzufügen...": Ebenen aus dem Stack nehmen/wieder aufnehmen
- Parameter jeder Ebene sind **jederzeit nachträglich änderbar**; Änderungen
  erscheinen nach kurzer Verzögerung in der Live-Vorschau

**„Übernehmen"** rechnet die Kette in voller Auflösung und macht das
Ergebnis zur neuen Bearbeitungsbasis (die Ebenen werden zurückgesetzt).
**„Zurücksetzen"** verwirft alles und lädt das Original.

### 5.2 Die 18 Werkzeuge

| # | Werkzeug | Kurzbeschreibung |
|---|---|---|
| 1 | Hintergrund / Gradienten | Entfernt Verlauf/Light Pollution (Median/Gauß/Polynom, mit Stärke-Mix) |
| 2 | Rauschreduktion | Non-Local-Means, bilateral oder Multiskalen-Wavelet |
| 3 | Deconvolution | Richardson-Lucy mit Gauß-PSF oder empirischer PSF aus den Bildsternen |
| 4 | Schärfen (Unsharp Mask) | Klassisches Schärfen, optional mit Stern-Schutzmaske |
| 5 | Lokaler Kontrast (CLAHE) | Localer Kontrast, bei RGB farbschonend nur auf dem L-Kanal |
| 6 | Sterne reduzieren | Verkleinert Sterne per weicher Maske (Nebel kommt besser zur Geltung) |
| 7 | Astro-Filter / Schmalband | Ha/OIII/SII/NII/Hβ-Simulation und Paletten (Hubble/SHO, HOO, Gold, Mondlicht) |
| 8 | Kanal-Mixer (RGB) | Volle 3×3-Matrix: Kanäle mischen, tauschen, Mono aus einem Kanal |
| 9 | Einfärben (Farbe) | Tint, multiplikativer Farbstich oder Duotone; Presets (Ha-Rot, OIII-Türkis ...) |
| 10 | Farbsättigung (RGB) | Sättigung erhöhen/vermindern |
| 11 | SCNR Grünreduktion (RGB) | Entfernt den typischen Grün-Stich aus Schmalbandaufnahmen |
| 12 | Hintergrund neutralisieren (RGB) | Farbkalibrierung des Himmelshintergrunds |
| 13 | Photometrische Farbkalibrierung (PCC) | Kanal-Verstärkungen aus echten Sternfarben (Gaia BP/RP) — Details in Kapitel 6.3 |
| 14 | HDR (Dynamikkompression) | Stauchung heller Großstrukturen — Details und Sterne bleiben erhalten (Kapitel 5.4) |
| 15 | Kurven | Tonwertkurve über Schatten/Mitteltöne/Lichter |
| 16 | Stretch (Histogramm / HT) | Schwarzpunkt/Mittelton/Weißpunkt wie in PixInsight |
| 17 | Stretch (Arcsinh) | Schonender Stretch für schwache Nebel |
| 18 | Größe ändern (Resize) | 10–400 % skalieren (Lanczos/bikubisch/bilinear/nearest), beim Verkleinern aliasfrei |

### 5.3 Automatikmodus (Toolbar „Automatik")
Ein Klick analysieren das Bild und konfiguriert eine passende Ebenen-Kette:
Gradient-Korrektur, Denoise, HDR und Hintergrund-Neutralisierung werden
**nur bei Bedarf** aktiviert, der Stretch immer — mit aus der Bildstatistik
abgeleiteten Parametern (Himmelsniveau, Rauschen, Dynamikumfang).
Danach bleibt jede Ebene manuell anpassbar. Die Analyse läuft im
Hintergrund, die Oberfläche friert nicht ein.

### 5.4 HDR (Dynamikkompression)
Problem: Helle Nebelkerne brennen aus, während schwache Nebelausläufer
unsichtbar bleiben. Das HDR-Werkzeug staucht nur die **hellsten
Großstrukturen** (Prinzip wie PixInsights HDRMultiscaleTransform):
Himmel, Sterne und Feindetails bleiben exakt unverändert. Nach einem
darauf folgenden Stretch sind schwache Nebel **und** helle Kerne
gleichzeitig sichtbar. Parameter: **Stärke** und **Strukturgröße** (px).

### 5.5 Selektive Masken (Toolbar „Masken...")
Objekte im Bild markieren und Farbwerkzeuge nur **innerhalb** oder
**außerhalb** der Auswahl wirken lassen. Die Farbwerkzeuge (Astro-Filter,
Kanal-Mixer, Einfärben, Sättigung, SCNR, Neutralisieren, HDR, Kurven)
haben dafür drei zusätzliche Optionen: *Maske anwenden*, *Masken-Quelle*,
*Maske invertieren*.

Drei Masken-Quellen im Masken-Dialog (rote Overlay-Vorschau mit
Flächenanteil-Anzeige):

1. **Sterne** — automatische Sterndetektion; Radius/Weichheit einstellbar.
   *Beispiel:* Nebel mit „Einfärben" einfärben, Sterne bleiben weiß.
2. **Helligkeit** — weicher Schwellwert auf der Luminanz.
   *Beispiel:* Nur die hellsten Pixel (Kerne) oder nur schwache Nebelbereiche bearbeiten.
3. **Manuell** — mit Pinsel oder Rechteck direkt auf die Vorschau malen
   (Weichzeichner, Löschen, Invertieren). Die Maske wird in Vollbild-
   auflösung gespeichert.

Pixel-Angaben (Radien, Pinselgröße) beziehen sich aufs Vollbild und
werden für die Vorschau automatisch herunter skaliert — Vorschau und
Endergebnis stimmen überein.

### 5.6 Speichern aus dem Werkzeugkasten
„Speichern..." rechnet die Kette in voller Auflösung und schreibt
TIFF (16-bit), PNG oder FITS (mono oder RGB). Liegt eine Plate-Solve-
Lösung vor (Kapitel 6), wird der **WCS-Header** mitgeschrieben —
**außer** die Kette ändert die Bildgeometrie (z. B. aktiver Resize);
dann wird der WCS weggelassen und das in der Statusmeldung vermerkt.

### 5.7 FITS-Header-Browser (Toolbar „FITS-Header...")
Öffnet eine FITS-Datei (vorbelegt ist die zuletzt geladene Datei) und
zeigt die Header-Karten aller HDUs in einer Tabelle (Keyword, Wert,
Kommentar). Per **Doppelklick** auf eine Karte bearbeiten Sie den Wert;
„Speichern" schreibt die Änderungen in die Datei zurück. Strukturelle
Karten (SIMPLE, BITPIX, NAXIS*, ...) sind schreibgeschützt.

---

## 6. Plate Solving (Astrometrie)

Plate Solving bestimmt die exakte Himmelsposition des Bildes (RA/Dec,
Bildmaßstab, Rotation) und speichert sie als **WCS** im FITS-Header —
damit erkennen andere Programme (PixInsight, Siril, astropy, Aladin),
welchen Himmelsausschnitt das Bild zeigt.

### 6.1 Gaia-Katalog beschaffen (einmalig)
Der Solver arbeitet mit einem **lokalen Gaia-DR3-Katalog** im `.npz`-Format.
Zwei Wege im Dialog „Plate Solving...":

- **„Katalog erstellen"**: lädt einen Ausschnitt direkt über das
  ESA-TAP-Portal (astroquery) — z. B. Kegelausschnitt um das Zielgebiet
  oder Gesamthimmel bis G≈15 (≈ 37 Mio. Sterne, ~0,8 GB). Internet nötig;
  bei Server-Fehlern (503) es später erneut versuchen.
- **„Aus XML importieren..."**: importiert eine XML/VOTable-Datei, z. B.
  aus dem Gaia-Archiv-Webinterface. Erkannte Spalten (case-insensitiv):
  `ra`, `dec`, `phot_g_mean_mag`, `pmra`, `pmdec`.

Der Katalog wird kompakt mit räumlichem Bin-Index gespeichert; die
**Eigenbewegung** der Sterne wird von der Gaia-Epoche 2016.0 auf das
Beobachtungsdatum propagiert.

### 6.2 Lösen mit Positions-Hinweis
1. Bild in den Werkzeugkasten laden
2. „Plate Solving..." öffnen, Katalog laden/erstellen
3. Grobe **RA/Dec** des Bildzentrums eingeben — als Dezimalgrad
   (`83.63, 22.01`) oder sexagesimal (`5:34:30, +22:00:45`) — plus
   groben Bildmaßstab (Bogenminuten/Pixel oder Bildgröße)
4. „Lösen" klicken. Der Solver: Sterndetektion (DAOStarFinder) →
   Katalog-Kegelabfrage → RANSAC-Ähnlichkeitstransformation (inkl.
   Spiegelungs-Zweig für gespiegelte Optik) → WCS-Fit (TAN + SIP)
5. Ergebnis prüfen: Zentrum, Maßstab, Rotation, RMS-Residuum
   (unter ~1" ist gut), zugeordnete Sterne
6. **„WCS für FITS-Export übernehmen"** klicken
7. In der Toolbox als FITS speichern — der WCS-Header wird mitgeschrieben

**Hinweise:** Eine neue Bildgeometrie (neues Bild laden oder Resize
übernehmen) invalidiert eine bestehende Lösung automatisch. Blind
Solving (ganz ohne Positions-Hinweis) ist nicht implementiert.

### 6.3 Photometrische Farbkalibrierung (PCC, Toolbar „PCC...")
Kalibriert die RGB-Kanäle anhand **echter Sternfarben** statt nur nach
Helligkeits-Statistiken:

1. Voraussetzung: erfolgreiches **Plate Solving** (Kapitel 6.2) — dabei
   werden WCS und Gaia-Katalog geladen. Der Katalog muss das **Format v2
   mit BP/RP-Farben** haben; ältere Kataloge bitte neu erstellen oder
   importieren (TAP-Download bzw. XML-Import mit
   `phot_bp_mean_mag`/`phot_rp_mean_mag`-Spalten).
2. „PCC..." öffnen und **„Analyse starten"** klicken. Die Analyse
   (Hintergrund-Thread): Sterndetektion → Zuordnung zum Katalog über
   die WCS → Apertur-Photometrie pro Kanal → robuste Farb-Fits
   (Sigma-Clipping) → Kanal-Verstärkungen.
3. Ergebnis prüfen (zugeordnete Sterne, Weißreferenz, Verstärkungen,
   Fit-RMS) und **„Als Ebene übernehmen"** klicken — die Verstärkungen
   landen als eigene Ebene „PCC" in der Kette und bleiben über die
   Regler nachträglich anpassbar.

Die Weißreferenz (Standard: Median-BP/RP der zugeordneten Sterne)
bestimmt, welche Sternfarbe nach der Kalibrierung farbneutral
erscheint.

### 6.4 Objekt-Annotationen
Nach einem erfolgreichen Plate Solving aktiviert die Checkbox
**„Annotationen (nach Plate Solve)"** unter der Vorschau ein Overlay:
NGC/IC-Objekte aus dem gebündelten **OpenNGC-Katalog** (14.027 Objekte,
Lizenz CC-BY-SA-4.0, siehe THIRD_PARTY_LICENSES.md) werden mit Kreis
und Label (Messier-/NGC-Name, optional Common Name wie „Andromeda
Galaxy") im Bild markiert. Objekte mit V-Mag > 14 werden ausgeblendet.
Ohne WCS-Lösung ist die Checkbox deaktiviert.

---

## 7. Häufige Fragen & Problemlösung

**Das Stacking-Ergebnis ist viel zu hell / gräulich.**
Der Astro-Stretch nach dem Stacking ist standardmäßig an. Prüfen Sie in
den Einstellungen den Schwarzpunkt („Hintergrund-Percentile") und den
Weißpunkt. Im Werkzeugkasten hilft der **Automatik**-Button oder das
Stretch-Werkzeug (Schwarzpunkt unter das Himmelsniveau legen).

**Das Alignment schlägt fehl / Bilder liegen nicht übereinander.**
- Methode `stars` verwenden (korrigiert auch Rotation und Skalierung)
- Genügend Sterne im Bild? Qualitätsfilter lockern (min. Sterne)
- Bei wenigen Frames: `translation` probieren
- 54 Frames mit beiden Methoden getestet: `stars` ist die robustere Wahl

**Schwarze Ränder am Bildrand nach dem Stacking.**
Das sollte durch die Gültigkeitsmasken nicht mehr vorkommen; falls doch:
Alignment-Methode wechseln oder Frames mit starker Rotation ausschließen.

**Der Gaia-Katalog-Download bricht mit Fehler 503 ab.**
Das ESA-TAP-Archiv ist zeitweise überlastet. Später erneut versuchen oder
den Katalog als XML/VOTable aus dem Gaia-Archiv-Webinterface herunterladen
und über „Aus XML importieren..." einlesen.

**Die GPU wird nicht erkannt.**
PixelNebula fällt automatisch auf die CPU zurück (langsamer, aber
korrekt). Für GPU-Beschleunigung: OpenCL-fähiger Treiber installieren
(AMD Adrenalin / NVIDIA Studio / Intel Arc) und neu starten.

**Die EXE startet nicht / SmartScreen warnt.**
Die EXE ist nicht codesigniert. „Weitere Informationen" → „Trotzdem
ausführen". Bei Antivirus-False-Positive: Ausnahme für den Ordner
`dist` anlegen oder die EXE selbst aus dem Quellcode bauen
(`build_exe.bat`).

**Die Vorschau in der Bildbearbeitung reagiert träge.**
Die Vorschau rechnet auf einer verkleinerten Kopie (max. 820 px); bei
sehr vielen aktiven Ebenen (besonders Denoise/Deconvolution) kurz warten
— „Übernehmen" rechnet ohnehin in voller Auflösung.

**Wo finde ich Handbuch und Lizenzen?**
Neben der EXE: `HANDBUCH.md`, `LICENSE`, `THIRD_PARTY_LICENSES.md`.
Im Programm: Toolbar **„Hilfe"** (Kurzanleitung, FAQ, Lizenzübersicht).

---

## 8. Lizenzen

PixelNebula ist **Open-Source-Software unter der GNU General Public
License v3.0** (Volltext in `LICENSE`): frei verwenden, verändern und
weitergeben — abgeleitete Werke müssen ebenfalls unter der GPL stehen.

Das Programm bündelt zahlreiche Open-Source-Komponenten (u. a. NumPy,
OpenCV, astropy, photutils, scikit-image, SciPy, CustomTkinter, rawpy/
LibRaw, astroquery, Pillow). Deren Lizenzen (überwiegend BSD-3-Clause,
MIT, Apache-2.0; certifi unter MPL-2.0, LibRaw unter LGPL/CDDL) sind in
**`THIRD_PARTY_LICENSES.md`** vollständig aufgeführt. Die Datei wird mit
`tools/generate_third_party_licenses.py` neu generiert, wenn sich die
Abhängigkeiten ändern.

---

## 9. Anhang: Glossar

| Begriff | Bedeutung |
|---|---|
| **Stacking** | Übereinanderlegen vieler Aufnahmen zur Rauschreduzierung |
| **FWHM** | Full Width at Half Maximum — Sterngröße; Maß für Seeing/Fokus |
| **Drizzle** | Verfahren zur Auflösungsverbesserung bei Unterabtastung |
| **Sigma-Clipping** | Statistisches Entfernen von Ausreißer-Pixeln beim Stacken |
| **WCS** | World Coordinate System — Himmelskoordinaten im FITS-Header |
| **Plate Solving** | Bestimmung der Himmelsposition eines Bildes anhand seiner Sterne |
| **Debayering** | Umwandlung des Bayer-Rohbildes in ein Farbbild |
| **Master-Frame** | Gemitteltes Kalibrierbild (Bias/Dark/Flat) zur Wiederverwendung |
| **SCNR** | Subtraktive Rauschreduktion des Grün-Kanals (Schmalband) |
| **RANSAC** | Robuster Parameterschätzer, der Ausreißer (Fehlzuordnungen) verwirft |

---

*PixelNebula · CHFDev – Christian Franke · GNU GPL v3.0 ·
https://www.gnu.org/licenses/gpl-3.0.html*
