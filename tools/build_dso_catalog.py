#!/usr/bin/env python3
"""
Erzeugt den gebündelten Deep-Sky-Katalog (assets/dso_catalog.npz)
aus den OpenNGC-CSV-Dateien.

Quelle: OpenNGC-Datenbank von Mattia Verga
        https://github.com/mattiaverga/OpenNGC
        Lizenz: CC-BY-SA-4.0 (Namensnennung + Weitergabe unter gleichen
        Bedingungen — siehe THIRD_PARTY_LICENSES.md)

Aufruf:
    py tools/build_dso_catalog.py <NGC.csv> [addendum.csv] [-o assets/dso_catalog.npz]

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
"""

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "assets" / "dso_catalog.npz"

ATTRIBUTION = (
    "Deep-Sky-Katalog basierend auf der OpenNGC-Datenbank von Mattia Verga, "
    "https://github.com/mattiaverga/OpenNGC (Lizenz: CC-BY-SA-4.0). "
    "Datenquellen von OpenNGC: NASA/IPAC NED, SIMBAD, HyperLeda u. a."
)


def parse_ra(s: str) -> float:
    """Sexagesimale RA ('HH:MM:SS.ss') -> Grad."""
    s = s.strip()
    if not s:
        return float("nan")
    parts = s.split(":")
    h = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    return (h + m / 60.0 + sec / 3600.0) * 15.0


def parse_dec(s: str) -> float:
    """Sexagesimale Dec ('+DD:MM:SS.s') -> Grad."""
    s = s.strip()
    if not s:
        return float("nan")
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    parts = s.split(":")
    d = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    return sign * (d + m / 60.0 + sec / 3600.0)


def parse_float(s: str) -> float:
    s = (s or "").strip()
    if not s:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def read_csv(path: Path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, delimiter=";"):
            ra = parse_ra(row.get("RA", ""))
            dec = parse_dec(row.get("Dec", ""))
            if not (np.isfinite(ra) and np.isfinite(dec)):
                continue
            mag = parse_float(row.get("V-Mag", ""))
            if not np.isfinite(mag):
                mag = parse_float(row.get("B-Mag", ""))
            messier = row.get("M", "").strip()
            rows.append({
                "name": row.get("Name", "").strip(),
                "type": row.get("Type", "").strip(),
                "ra": ra,
                "dec": dec,
                "mag": mag,
                "size": parse_float(row.get("MajAx", "")),
                "messier": f"M{messier}" if messier else "",
                "common": (row.get("Common names", "") or "").strip()[:60],
            })
    return rows


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    out = DEFAULT_OUT
    if "-o" in sys.argv:
        out = Path(sys.argv[sys.argv.index("-o") + 1])
    if not args:
        print("Usage: py tools/build_dso_catalog.py <NGC.csv> [addendum.csv] [-o out.npz]")
        return 2

    rows = []
    for csv_path in args:
        p = Path(csv_path)
        r = read_csv(p)
        print(f"{p.name}: {len(r)} Objekte")
        rows.extend(r)

    n = len(rows)

    def bstrings(values):
        """Strings als Byte-Arrays speichern (kompakt, 1 Byte/Zeichen)."""
        return np.array([str(v).encode("utf-8") for v in values])

    names = bstrings([r["name"] for r in rows])
    types = bstrings([r["type"] for r in rows])
    ra = np.array([r["ra"] for r in rows], dtype=np.float64)
    dec = np.array([r["dec"] for r in rows], dtype=np.float64)
    mag = np.array([r["mag"] for r in rows], dtype=np.float32)
    size = np.array([r["size"] for r in rows], dtype=np.float32)
    messier = bstrings([r["messier"] for r in rows])
    common = bstrings([r["common"] for r in rows])

    meta = {
        "source": "OpenNGC (Mattia Verga)",
        "url": "https://github.com/mattiaverga/OpenNGC",
        "license": "CC-BY-SA-4.0",
        "attribution": ATTRIBUTION,
        "count": n,
        "built": datetime.now(timezone.utc).isoformat(),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        name=names, type=types, ra=ra, dec=dec, mag=mag,
        size_arcmin=size, messier=messier, common=common,
        meta=np.str_(json.dumps(meta, ensure_ascii=False)),
    )
    print(f"Gespeichert: {out} ({n} Objekte, {out.stat().st_size} Bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
