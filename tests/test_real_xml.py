"""
Praxistest: echte VOTable-XML vom Gaia-TAP-Sync-Endpunkt herunterladen
(wie der Download aus dem Webinterface), dann import_votable + Solve.
Benötigt Internet.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import os as _os
if _os.environ.get("PN_ONLINE") != "1":
    print("SKIP: Online-Test — mit PN_ONLINE=1 aktivieren")
    sys.exit(0)


import tempfile
from pathlib import Path

import numpy as np
import requests

from core.catalog import GaiaCatalog

TMP = Path(tempfile.mkdtemp(prefix="pn_realxml_"))
XML = TMP / "gaia_real.xml"
NPZ = TMP / "gaia_real.npz"

ADQL = ("SELECT TOP 500 source_id, ra, dec, phot_g_mean_mag, pmra, pmdec "
        "FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < 11 "
        "AND CONTAINS(POINT('ICRS', ra, dec), "
        "CIRCLE('ICRS', 56.75, 24.12, 0.5)) = 1")

print("Lade echte VOTable-XML vom TAP-Sync-Endpunkt ...", flush=True)
r = requests.post(
    "https://gea.esac.esa.int/tap-server/tap/sync",
    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
          "QUERY": ADQL},
    timeout=120)
r.raise_for_status()
XML.write_bytes(r.content)
print(f"XML heruntergeladen: {XML.stat().st_size} Bytes", flush=True)
print("Erste Zeile:", r.text[:120].replace("\n", " "), flush=True)

print("Importiere ...", flush=True)
logs = []
GaiaCatalog.import_votable(str(XML), str(NPZ), log_cb=lambda m: (logs.append(m), print("  " + m, flush=True)))
cat = GaiaCatalog(str(NPZ))
print(f"Katalog: {len(cat)} Sterne", flush=True)
info = cat.info()
print(f"Info: {info}", flush=True)

ok = len(cat) > 50
res = cat.cone_query(56.75, 24.12, 0.5)
print(f"Kegelabfrage: {res['ra'].size} Sterne im Feld", flush=True)
ok = ok and res["ra"].size > 50
# propagation prüfen: pm-Spalten vorhanden?
print(f"pmra-Bereich: {float(cat.pmra.min()):.2f} .. {float(cat.pmra.max()):.2f} mas/yr", flush=True)

print()
print("ERGEBNIS:", "BESTANDEN" if ok else "FEHLGESCHLAGEN")
sys.exit(0 if ok else 1)
