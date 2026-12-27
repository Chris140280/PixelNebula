"""
Gebündelter Deep-Sky-Katalog (NGC/IC + Addendum) fuer Annotationen.

Datenbasis: OpenNGC-Datenbank von Mattia Verga
(https://github.com/mattiaverga/OpenNGC, Lizenz CC-BY-SA-4.0).
Die kompakte Datei assets/dso_catalog.npz wird mit
tools/build_dso_catalog.py aus den OpenNGC-CSV-Dateien erzeugt.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_CAT_CACHE: Optional["DsoCatalog"] = None

# OpenNGC-Typcodes -> deutsche Kurzlabels (fuer die Annotation)
TYPE_LABELS = {
    "G": "Galaxie", "GPair": "Galaxienpaar", "GTrpl": "Galaxientrio",
    "GCl": "Galaxienhaufen", "GGroup": "Galaxiengruppe",
    "OCl": "Offener Haufen", "GCl+OCl": "Haufen",
    "GC": "Kugelhaufen", "Cl": "Sternhaufen", "Cl+N": "Haufen+Nebel",
    "Neb": "Nebel", "EN": "Emissionsnebel", "RN": "Reflexionsnebel",
    "PN": "Planetarischer Nebel", "SNR": "Supernova-Überrest",
    "HII": "H-II-Region", "DrkN": "Dunklenebel", "DN": "Dunklenebel",
    "*": "Stern", "**": "Doppelstern", "Dup": "Doppelstern",
    "Ass": "Assoziation", "Star": "Stern", "Other": "Objekt",
}


def _default_catalog_path() -> Path:
    """Findet assets/dso_catalog.npz (Quelle, Bundle oder EXE-Verzeichnis)."""
    candidates = []
    # PyInstaller-Bundle
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "dso_catalog.npz")
    # Quellcode: Projektwurzel = Elternverzeichnis von core/
    candidates.append(Path(__file__).resolve().parent.parent
                      / "assets" / "dso_catalog.npz")
    # Neben der EXE
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent
                          / "assets" / "dso_catalog.npz")
    for c in candidates:
        if c.exists():
            return c
    return candidates[-1] if candidates else Path("assets/dso_catalog.npz")


class DsoCatalog:
    """Kompakter Deep-Sky-Katalog mit Kegelabfrage."""

    def __init__(self, path: Optional[str] = None):
        self.path = str(path or _default_catalog_path())
        data = np.load(self.path, allow_pickle=False)
        self.name = np.char.decode(data["name"], "utf-8")
        self.type = np.char.decode(data["type"], "utf-8")
        self.ra = data["ra"]
        self.dec = data["dec"]
        self.mag = data["mag"]
        self.size_arcmin = data["size_arcmin"]
        self.messier = np.char.decode(data["messier"], "utf-8")
        self.common = np.char.decode(data["common"], "utf-8")
        self.meta = json.loads(str(data["meta"]))

    def __len__(self) -> int:
        return int(self.ra.shape[0])

    @classmethod
    def load_default(cls) -> "DsoCatalog":
        """Laedt den gebündelten Katalog (mit Cache)."""
        global _CAT_CACHE
        if _CAT_CACHE is None:
            _CAT_CACHE = cls()
        return _CAT_CACHE

    def cone_query(self, ra_deg: float, dec_deg: float,
                   radius_deg: float) -> Dict[str, np.ndarray]:
        """
        Kegelabfrage um (ra, dec) mit Radius in Grad.

        Returns:
            Dict mit Arrays 'name', 'type', 'ra', 'dec', 'mag',
            'size_arcmin', 'messier', 'common', 'label' (anzeigefertig).
        """
        ra1 = np.radians(self.ra)
        dec1 = np.radians(self.dec)
        ra2 = math.radians(float(ra_deg))
        dec2 = math.radians(float(dec_deg))
        cosd = (np.sin(dec1) * math.sin(dec2)
                + np.cos(dec1) * math.cos(dec2) * np.cos(ra1 - ra2))
        dist = np.degrees(np.arccos(np.clip(cosd, -1.0, 1.0)))
        keep = dist <= float(radius_deg)
        idx = np.nonzero(keep)[0]

        labels = []
        for i in idx:
            labels.append(self._make_label(i))

        return {
            "name": self.name[idx],
            "type": self.type[idx],
            "ra": self.ra[idx],
            "dec": self.dec[idx],
            "mag": self.mag[idx],
            "size_arcmin": self.size_arcmin[idx],
            "messier": self.messier[idx],
            "common": self.common[idx],
            "label": np.array(labels),
            "index": idx,
        }

    def _make_label(self, i: int) -> str:
        """Anzeige-Label: Messier-/NGC-Name + optional Common Name."""
        parts = []
        messier = self.messier[i].strip()
        if messier:
            # Fuehrende Nullen entfernen: 'M031' -> 'M31'
            prefix = messier[0]
            digits = messier[1:].lstrip("0") or "0"
            parts.append(prefix + digits)
        name = self.name[i]
        if name and name not in parts:
            parts.append(name)
        label = " ".join(parts) if parts else name
        common = self.common[i].strip()
        if common:
            # Nur den ersten Common Name (vor Komma)
            first = common.split(",")[0].strip()
            if first and first.lower() not in label.lower():
                label += f" ({first})"
        return label

    def type_label(self, type_code: str) -> str:
        return TYPE_LABELS.get(type_code, type_code or "Objekt")
