"""
Zentrale Versionsverwaltung fuer PixelNebula.

Diese Datei ist die EINZIGE Quelle fuer die Programmversion.
Alle anderen Stellen werden aus ihr synchronisiert:

    py tools/sync_version.py           (schreibt PixelNebula.iss + version_info.txt)
    py tools/sync_version.py --check   (prueft nur, Exit-Code 1 bei Abweichung)

gui/help_dialog.py importiert die Version direkt von hier.

Vor einem Release: __version__ hier erhoehen, dann sync_version.py
ausfuehren und die Aenderungen committen.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
"""

__version__ = "2.1.0"


def version_tuple():
    """Version als Tupel von Integers, z. B. (2, 1, 0)."""
    return tuple(int(x) for x in __version__.split("."))


def four_part() -> str:
    """Vierteilige Version als String, z. B. '2.1.0.0' (Windows-Metadaten)."""
    parts = list(version_tuple()) + [0, 0, 0, 0]
    return ".".join(str(p) for p in parts[:4])


def four_tuple():
    """Vierteilige Version als Tupel, z. B. (2, 1, 0, 0)."""
    parts = list(version_tuple()) + [0, 0, 0, 0]
    return tuple(parts[:4])
