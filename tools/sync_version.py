#!/usr/bin/env python3
"""
Synchronisiert die PixelNebula-Version aus _version.py in alle
abhaengigen Dateien:

  - PixelNebula.iss     (#define AppVersion "x.y.z")
  - version_info.txt    (FileVersion/ProductVersion, filevers/prodvers)
  - gui/help_dialog.py  (wird nicht geschrieben, nur geprueft:
                         die GUI importiert die Version aus _version.py)

Aufruf:
    py tools/sync_version.py           schreibt die Dateien
    py tools/sync_version.py --check   prueft nur (Exit 1 bei Abweichung)

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _version  # noqa: E402

ISS = ROOT / "PixelNebula.iss"
VERSION_INFO = ROOT / "version_info.txt"
HELP_DIALOG = ROOT / "gui" / "help_dialog.py"


def sync_iss(version: str, check_only: bool) -> bool:
    text = ISS.read_text(encoding="utf-8")
    pattern = re.compile(r'#define AppVersion "[^"]*"')
    new_line = f'#define AppVersion "{version}"'
    new_text, n = pattern.subn(new_line, text, count=1)
    if n != 1:
        print(f"FEHLER: '#define AppVersion' in {ISS.name} nicht gefunden.")
        return False
    if new_text == text:
        print(f"OK: {ISS.name} ist aktuell ({version})")
        return True
    if check_only:
        print(f"ABWEICHUNG: {ISS.name} enthaelt nicht {version}")
        return False
    ISS.write_text(new_text, encoding="utf-8")
    print(f"Aktualisiert: {ISS.name} -> {version}")
    return True


def sync_version_info(version: str, check_only: bool) -> bool:
    text = VERSION_INFO.read_text(encoding="utf-8")
    four = _version.four_part()
    tup = _version.four_tuple()
    tup_str = "(" + ", ".join(str(x) for x in tup) + ")"

    new_text = text
    new_text, n1 = re.subn(r"filevers=\([\d, ]*\)", f"filevers={tup_str}", new_text, count=1)
    new_text, n2 = re.subn(r"prodvers=\([\d, ]*\)", f"prodvers={tup_str}", new_text, count=1)
    new_text, n3 = re.subn(
        r"StringStruct\(u'FileVersion', u'[^']*'\)",
        f"StringStruct(u'FileVersion', u'{four}')", new_text, count=1)
    new_text, n4 = re.subn(
        r"StringStruct\(u'ProductVersion', u'[^']*'\)",
        f"StringStruct(u'ProductVersion', u'{four}')", new_text, count=1)
    if min(n1, n2, n3, n4) != 1:
        print(f"FEHLER: Versionsfelder in {VERSION_INFO.name} nicht vollstaendig gefunden.")
        return False
    if new_text == text:
        print(f"OK: {VERSION_INFO.name} ist aktuell ({four})")
        return True
    if check_only:
        print(f"ABWEICHUNG: {VERSION_INFO.name} enthaelt nicht {four}")
        return False
    VERSION_INFO.write_text(new_text, encoding="utf-8")
    print(f"Aktualisiert: {VERSION_INFO.name} -> {four}")
    return True


def check_help_dialog(version: str) -> bool:
    text = HELP_DIALOG.read_text(encoding="utf-8")
    if re.search(r"^APP_VERSION\s*=\s*\"", text, flags=re.M):
        print(f"ABWEICHUNG: {HELP_DIALOG.name} enthaelt noch eine "
              f"feste APP_VERSION — bitte auf _version.py-Import umstellen.")
        return False
    if "_version" not in text:
        print(f"ABWEICHUNG: {HELP_DIALOG.name} importiert _version nicht.")
        return False
    print(f"OK: {HELP_DIALOG.name} bezieht die Version aus _version.py ({version})")
    return True


def main() -> int:
    check_only = "--check" in sys.argv
    version = _version.__version__
    print(f"PixelNebula Version (aus _version.py): {version}"
          + ("  [nur Pruefung]" if check_only else ""))

    ok = True
    ok &= sync_iss(version, check_only)
    ok &= sync_version_info(version, check_only)
    ok &= check_help_dialog(version)

    if not ok:
        print("\nERGEBNIS: Abweichungen gefunden."
              + ("" if check_only else " (teilweise synchronisiert)"))
        return 1
    print("\nERGEBNIS: Alle Versionsstellen sind konsistent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
