"""
Test: XML/VOTable-Import fuer den Gaia-Katalog (core/catalog.py
import_votable) — headless mit synthetischen VOTable-Dateien.

Ausfuehrung:
    py tests/test_catalog_import.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import tempfile
from pathlib import Path

import numpy as np

from core.catalog import GaiaCatalog

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
    if not cond:
        FAILURES.append(name)


TMP = Path(tempfile.mkdtemp(prefix="pn_xmlimport_"))

VOTABLE_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE>
    <TABLE>
      <FIELD name="source_id" datatype="long"/>
      <FIELD name="{ra}" datatype="double" unit="deg"/>
      <FIELD name="{dec}" datatype="double" unit="deg"/>
      {mag_field}
      {pm_fields}
      <DATA>
        <TABLEDATA>
          {rows}
        </TABLEDATA>
      </DATA>
    </TABLE>
  </RESOURCE>
</VOTABLE>
"""


def make_votable(path, rows, ra="ra", dec="dec", mag=True, pm=True):
    mag_field = ('<FIELD name="phot_g_mean_mag" datatype="float" unit="mag"/>'
                 if mag else "")
    pm_fields = (""
                 if not pm else
                 '<FIELD name="pmra" datatype="float" unit="mas/yr"/>\n'
                 '      <FIELD name="pmdec" datatype="float" unit="mas/yr"/>')
    trs = []
    for i, (r, d, m, pmra, pmdec) in enumerate(rows):
        tds = [f"<TD>{i + 1}</TD>", f"<TD>{r}</TD>", f"<TD>{d}</TD>"]
        if mag:
            tds.append(f"<TD>{m}</TD>")
        if pm:
            tds.append(f"<TD>{pmra}</TD>")
            tds.append(f"<TD>{pmdec}</TD>")
        trs.append("<TR>" + "".join(tds) + "</TR>")
    xml = VOTABLE_TEMPLATE.format(ra=ra, dec=dec, mag_field=mag_field,
                                  pm_fields=pm_fields, rows="\n          ".join(trs))
    Path(path).write_text(xml, encoding="utf-8")
    return str(path)


ROWS = [
    (56.75, 24.12, 10.5, 1.5, -2.0),
    (56.80, 24.10, 12.3, 0.0, 0.0),
    (57.10, 23.90, 14.9, -3.2, 1.1),
    (100.0, -20.0, 9.9, 5.0, 5.0),
    (101.5, -19.5, 16.2, 0.0, 0.0),
]

print("=== 1. Standard-VOTable (Gaia-Spaltennamen) ===")
xml1 = make_votable(TMP / "cat1.xml", ROWS)
out1 = str(TMP / "cat1.npz")
logs = []
GaiaCatalog.import_votable(xml1, out1, log_cb=logs.append)
cat = GaiaCatalog(out1)
check("Import: Anzahl", len(cat) == len(ROWS), f"({len(cat)})")
check("Import: ra/dec erhalten",
      np.allclose(np.sort(cat.ra), np.sort([r[0] for r in ROWS]))
      and np.allclose(np.sort(cat.dec), np.sort([r[1] for r in ROWS])))
check("Import: mag erhalten",
      np.allclose(np.sort(cat.mag), np.sort([r[2] for r in ROWS])))
check("Import: pmra/pmdec erhalten",
      np.allclose(np.sort(cat.pmra), np.sort([r[3] for r in ROWS]))
      and np.allclose(np.sort(cat.pmdec), np.sort([r[4] for r in ROWS])))
check("Import: Meta-Region", cat.meta.get("region") == "votable-import")
check("Import: Meta mag_limit aus Max", cat.meta.get("mag_limit") == 17.0,
      f"({cat.meta.get('mag_limit')})")
check("Import: Log ausgegeben", len(logs) >= 3)

# Kegelabfrage funktioniert auf importiertem Katalog
res = cat.cone_query(56.75, 24.12, 1.0)
check("Import: Kegelabfrage findet Sterne", res["ra"].size == 3,
      f"({res['ra'].size})")

print("=== 2. Magnitudenfilter ===")
out2 = str(TMP / "cat2.npz")
GaiaCatalog.import_votable(xml1, out2, mag_limit=13.0)
cat2 = GaiaCatalog(out2)
check("Filter G<13: nur helle Sterne", len(cat2) == 3, f"({len(cat2)})")
check("Filter: Meta-Limit", cat2.meta.get("mag_limit") == 13.0)

print("=== 3. Grossbuchstaben-Spalten (RA/DEC) ===")
xml3 = make_votable(TMP / "cat3.xml", ROWS, ra="RA", dec="DEC")
out3 = str(TMP / "cat3.npz")
GaiaCatalog.import_votable(xml3, out3)
cat3 = GaiaCatalog(out3)
check("Case-insensitive Spalten", len(cat3) == len(ROWS))

print("=== 4. Ohne pm-Spalten ===")
xml4 = make_votable(TMP / "cat4.xml", ROWS, pm=False)
out4 = str(TMP / "cat4.npz")
GaiaCatalog.import_votable(xml4, out4)
cat4 = GaiaCatalog(out4)
check("Ohne pm: Nullen", len(cat4) == len(ROWS)
      and np.all(cat4.pmra == 0) and np.all(cat4.pmdec == 0))

print("=== 5. Ohne mag-Spalte ===")
xml5 = make_votable(TMP / "cat5.xml", ROWS, mag=False, pm=False)
out5 = str(TMP / "cat5.npz")
GaiaCatalog.import_votable(xml5, out5)
cat5 = GaiaCatalog(out5)
check("Ohne mag: Import laeuft", len(cat5) == len(ROWS))
check("Ohne mag: Limit unbekannt", cat5.meta.get("mag_limit") is None)

print("=== 6. Fehlerfaelle ===")
# XML ohne ra/dec
bad = TMP / "bad.xml"
bad.write_text("""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE><TABLE>
    <FIELD name="source_id" datatype="long"/>
    <DATA><TABLEDATA><TR><TD>1</TD></TR></TABLEDATA></DATA>
  </TABLE></RESOURCE>
</VOTABLE>""", encoding="utf-8")
try:
    GaiaCatalog.import_votable(str(bad), str(TMP / "bad.npz"))
    check("Fehlende RA/Dec -> ValueError", False)
except ValueError as e:
    check("Fehlende RA/Dec -> ValueError", "RA/Dec" in str(e), f"({str(e)[:50]})")

# Zu strenger Filter
try:
    GaiaCatalog.import_votable(xml1, str(TMP / "none.npz"), mag_limit=1.0)
    check("Zu strenger Filter -> ValueError", False)
except ValueError:
    check("Zu strenger Filter -> ValueError", True)

# Nicht existierende Datei
try:
    GaiaCatalog.import_votable(str(TMP / "gibtsnicht.xml"), str(TMP / "x.npz"))
    check("Fehlende Datei -> Exception", False)
except Exception:
    check("Fehlende Datei -> Exception", True)

print("=== 7. Epochenpropagation auf importiertem Katalog ===")
res = cat.cone_query(56.75, 24.12, 1.0, epoch=2016.0 + 10.0)
# Stern 1: pmra=1.5, pmdec=-2.0 mas/yr -> nach 10 Jahren verschoben
expected_dec = 24.12 + (-2.0 * 10.0) / 3.6e6
found = np.any(np.abs(res["dec"] - expected_dec) < 1e-9)
check("Propagation auf Import korrekt", found)

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE XML-IMPORT-TESTS BESTANDEN")
print(f"Temp: {TMP}")
