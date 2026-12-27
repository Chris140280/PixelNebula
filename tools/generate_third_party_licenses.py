"""
Generator fuer THIRD_PARTY_LICENSES.md

Ermittelt die abhaengige Paketliste (direkte Abhaengigkeiten aus
requirements.txt plus transitive Abhaengigkeiten via importlib.metadata)
und schreibt eine Third-Party-Lizenzuebersicht als Markdown.

Aufruf:
    py tools/generate_third_party_licenses.py

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
"""

import re
import sys
from pathlib import Path
import importlib.metadata as md

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements.txt"
OUTPUT = ROOT / "THIRD_PARTY_LICENSES.md"

# Kuratierte SPDX-Lizenzausdruecke, wo die Paket-Metadaten ungenau oder
# irrefuehrend sind (Stand der Prüfung: siehe Generierungsdatum in der Datei)
CURATED_LICENSE = {
    "customtkinter": "MIT",
    "scipy": "BSD-3-Clause",
    "scikit-image": "BSD-3-Clause",
    "opencv-python": "Apache-2.0",
    "opencv-python-headless": "Apache-2.0",
    "certifi": "MPL-2.0",
    "pyerfa": "BSD-3-Clause",
    "charset-normalizer": "MIT",
    "rawpy": "MIT",
    "pyopencl": "MIT",
    "tkinter": "PSF-2.0",
    "pyinstaller": "GPL-2.0-or-later WITH PyInstaller-bootloader-exception",
}

# Zusaetzliche Hinweise pro Paket
NOTES = {
    "rawpy": ("Enthält LibRaw-Binaries: LibRaw steht unter LGPL-2.1-or-later "
              "oder CDDL-1.0 (dual lizenziert)."),
    "numpy": ("Enthält gebündelte Komponenten unter 0BSD, MIT, Zlib und CC0-1.0."),
    "certifi": ("Enthält das Mozilla-CA-Zertifikatbundle (MPL-2.0)."),
    "pyinstaller": ("Nur Build-Werkzeug — wird nicht in die EXE eingebettet. "
                    "Die Bootloader-Ausnahme erlaubt die Weitergabe von "
                    "damit erstellten Executables unter beliebigen Lizenzen."),
    "tkinter": ("Bestandteil der Python-Standardbibliothek (PSF-Lizenz)."),
}

# Nur Build-Werkzeuge — nicht Bestandteil der verteilten EXE
BUILD_TOOLS = {
    "pyinstaller", "altgraph", "macholib", "pefile",
    "pyinstaller-hooks-contrib",
}

# Statische Eintraege (Stdlib, nicht als Distribution aufloesbar)
STATIC_ROWS = [
    {"key": "python-stdlib", "name": "Python Standardbibliothek (inkl. tkinter)",
     "version": "3.14", "license": "PSF-2.0",
     "author": "Python Software Foundation", "url": "https://www.python.org/",
     "note": NOTES["tkinter"]},
    {"key": "openngc-dso", "name": "OpenNGC Deep-Sky-Katalog (assets/dso_catalog.npz)",
     "version": "Stand 2025-12", "license": "CC-BY-SA-4.0",
     "author": "Mattia Verga (OpenNGC)",
     "url": "https://github.com/mattiaverga/OpenNGC",
     "note": ("NGC/IC-Objekt-Datenbank fuer die Objekt-Annotationen "
              "(14027 Objekte). CC-BY-SA-4.0 erfordert Namensnennung und "
              "Weitergabe unter gleichen Bedingungen — durch die GPL-3.0 von "
              "PixelNebula erfuellt (One-Way-Kompatibilitaet von CC-BY-SA-4.0 "
              "zu GPLv3). Erzeugt mit tools/build_dso_catalog.py aus den "
              "OpenNGC-CSV-Dateien. Datenquellen von OpenNGC: NASA/IPAC NED, "
              "SIMBAD, HyperLeda u. a.")},
]

CLASSIFIER_MAP = {
    "MIT License": "MIT",
    "BSD License": "BSD-3-Clause",
    "Apache Software License": "Apache-2.0",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "Mozilla Public License 1.1 (MPL 1.1)": "MPL-1.1",
    "GNU Lesser General Public License v2 or later (LGPLv2+)": "LGPL-2.0-or-later",
    "GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "GNU General Public License v2 (GPLv2)": "GPL-2.0-only",
    "GNU General Public License v3 (GPLv3)": "GPL-3.0-only",
    "Python Software Foundation License": "PSF-2.0",
    "zlib/libpng License": "Zlib",
    "ISC License (ISCL)": "ISC",
    "The Unlicense (Unlicense)": "Unlicense",
}

COPYLEFT_PATTERN = re.compile(r"GPL|LGPL|AGPL|MPL|EPL|CDDL|CPL|CC-BY-SA", re.IGNORECASE)


def normalize(name: str) -> str:
    """PEP-503-Normalisierung von Paketnamen."""
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement(entry: str):
    """Extrahiert (name, ist_extra) aus einer Requires-Dist-Zeile."""
    entry = entry.strip()
    if not entry:
        return None, False
    is_extra = "extra ==" in entry
    # Name = alles vor dem ersten Versionsvergleich/Klammer/Leerzeichen
    m = re.match(r"^([A-Za-z0-9._-]+)", entry)
    if not m:
        return None, is_extra
    return m.group(1), is_extra


def direct_dependencies():
    """Liest die direkten Abhaengigkeiten aus requirements.txt."""
    deps = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, _ = parse_requirement(line)
        if name:
            deps.append(name)
    return deps


def dependency_closure(roots):
    """Transitive Huelle aller Abhaengigkeiten (ohne Extra-Abhaengigkeiten)."""
    seen = {}
    queue = list(roots)
    while queue:
        name = queue.pop(0)
        key = normalize(name)
        if key in seen:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            seen[key] = None
            continue
        seen[key] = dist
        for req in dist.requires or []:
            dep_name, is_extra = parse_requirement(req)
            if dep_name and not is_extra:
                queue.append(dep_name)
    return seen


def detect_license(dist, key):
    """Ermittelt den Lizenz-Ausdruck: kuratiert > License-Expression >
    Classifier > License-Feld."""
    if key in CURATED_LICENSE:
        return CURATED_LICENSE[key]
    meta = dist.metadata
    expr = (meta.get("License-Expression") or "").strip()
    if expr:
        return " ".join(expr.split())
    for classifier in meta.get_all("Classifier") or []:
        if "License :: OSI Approved ::" in classifier:
            short = classifier.split("License :: OSI Approved ::")[-1].strip()
            if short in CLASSIFIER_MAP:
                return CLASSIFIER_MAP[short]
            return short
    raw = (meta.get("License") or "").strip()
    if raw:
        first = " ".join(raw.split())[:80]
        return first + (" …" if len(" ".join(raw.split())) > 80 else "")
    return "siehe Projektseite"


def author_of(dist):
    meta = dist.metadata
    author = (meta.get("Author") or "").strip()
    email = (meta.get("Author-email") or "").strip()
    if author and email and email not in author:
        return f"{author} <{email}>"
    return author or email or "siehe Projektseite"


def homepage_of(dist):
    meta = dist.metadata
    home = (meta.get("Home-page") or "").strip()
    if home:
        return home
    for url in meta.get_all("Project-URL") or []:
        if "Source" in url or "Homepage" in url or "Repository" in url:
            return url.split(",", 1)[-1].strip()
    urls = meta.get_all("Project-URL") or []
    if urls:
        return urls[0].split(",", 1)[-1].strip()
    return ""


def main():
    roots = direct_dependencies()
    dists = dependency_closure(roots)

    rows = []
    build_rows = []
    missing = []
    for key in sorted(dists):
        dist = dists[key]
        if dist is None:
            if key not in ("tkinter",):
                missing.append(key)
            continue
        name = dist.metadata.get("Name") or key
        row = {
            "key": key,
            "name": name,
            "version": dist.version,
            "license": detect_license(dist, key),
            "author": author_of(dist),
            "url": homepage_of(dist),
            "note": NOTES.get(key, ""),
        }
        if key in BUILD_TOOLS:
            build_rows.append(row)
        else:
            rows.append(row)
    rows.extend(STATIC_ROWS)
    rows.sort(key=lambda r: r["name"].lower())

    def render_table(items):
        out = ["| Komponente | Version | Lizenz | Autor/Copyright | Projektseite |",
               "|---|---|---|---|---|"]
        for r in items:
            author = r["author"].replace("|", "\\|")[:60]
            url = r["url"][:70]
            out.append(f"| {r['name']} | {r['version']} | {r['license']} | "
                       f"{author} | {url} |")
        return out

    from datetime import date
    lines = []
    lines.append("# Third-Party-Lizenzen — PixelNebula")
    lines.append("")
    lines.append(f"Stand: {date.today().isoformat()} — automatisch generiert mit "
                 "`tools/generate_third_party_licenses.py` (bei Abhängigkeits-"
                 "änderungen neu ausführen).")
    lines.append("")
    lines.append("PixelNebula selbst steht unter der **GNU General Public License "
                 "v3.0** (siehe `LICENSE`). Das Programm bündelt bzw. verwendet "
                 "die folgenden Open-Source-Komponenten. Die jeweiligen "
                 "Lizenztexte bleiben Eigentum der genannten Autoren und sind "
                 "auf den verlinkten Projektseiten bzw. in den Paketquellen "
                 "einsehbar.")
    lines.append("")
    lines.append("## Übersicht der Komponenten (Bestandteil der Anwendung)")
    lines.append("")
    lines.extend(render_table(rows))
    lines.append("")

    if build_rows:
        lines.append("## Build-Werkzeuge (nicht Bestandteil der EXE)")
        lines.append("")
        lines.extend(render_table(build_rows))
        lines.append("")

    copyleft = [r for r in rows + build_rows
                if COPYLEFT_PATTERN.search(r["license"])]
    if copyleft:
        lines.append("## Copyleft-Komponenten (Hinweise)")
        lines.append("")
        lines.append("Folgende Komponenten stehen unter Copyleft-Lizenzen. "
                     "Bei Weitergabe der EXE sind deren Lizenzbedingungen zu "
                     "beachten:")
        lines.append("")
        for r in copyleft:
            lines.append(f"- **{r['name']} {r['version']}** — {r['license']}"
                         + (f" — {r['note']}" if r["note"] else ""))
        lines.append("")

    noted = [r for r in rows if r["note"] and r not in copyleft]
    if noted:
        lines.append("## Weitere Hinweise")
        lines.append("")
        for r in noted:
            lines.append(f"- **{r['name']} {r['version']}** ({r['license']}): "
                         f"{r['note']}")
        lines.append("")

    if missing:
        lines.append("## Nicht auflösbare Paketnamen")
        lines.append("")
        lines.append("Folgende Namen aus requirements.txt/Abhängigkeiten "
                     "konnten nicht als installiertes Paket aufgelöst werden "
                     "(z. B. Stdlib-Module): " + ", ".join(sorted(missing)))
        lines.append("")

    lines.append("## Vollständige Lizenztexte")
    lines.append("")
    lines.append("- PixelNebula: `LICENSE` (GNU GPL v3.0, Volltext)")
    lines.append("- Drittkomponenten: Die vollständigen Lizenztexte liegen in "
                 "den jeweiligen Paketverzeichnissen der Python-Installation "
                 "(meist `LICENSE`/`COPYING` im Paketordner) und auf den oben "
                 "verlinkten Projektseiten.")
    lines.append("")

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Geschrieben: {OUTPUT} ({len(rows)} Komponenten)")
    if missing:
        print(f"Nicht aufgeloest: {sorted(missing)}")


if __name__ == "__main__":
    sys.exit(main())
