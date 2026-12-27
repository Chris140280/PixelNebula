"""Tests fuer den Deep-Sky-Katalog und das Annotations-Overlay."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np

from core.dso_catalog import DsoCatalog

print("=== 1. Katalog laden ===")
cat = DsoCatalog.load_default()
assert len(cat) > 10000, f"Katalog zu klein: {len(cat)}"
print(f"[PASS] {len(cat)} Objekte aus {cat.path}")

print("=== 2. Kegelabfrage um M31 (Andromeda) ===")
objs = cat.cone_query(10.6848, 41.2691, 3.0)
labels = [str(l) for l in objs["label"]]
assert any("M31" in l for l in labels), f"M31 fehlt: {labels}"
assert any("Andromeda" in l for l in labels), "Common Name fehlt"
assert any("M32" in l for l in labels), "M32 fehlt"
print(f"[PASS] {len(labels)} Objekte, Labels: {labels[:4]}")

print("=== 3. Messier-Normalisierung (M031 -> M31) ===")
idx = int(np.nonzero(cat.name == "NGC0224")[0][0])
label = cat._make_label(idx)
assert label.startswith("M31 "), f"Label falsch: {label}"
assert "M031" not in label, "Fuehrende Null nicht entfernt"
print(f"[PASS] Label: {label}")

print("=== 4. Typ-Labels ===")
assert cat.type_label("G") == "Galaxie"
assert cat.type_label("PN") == "Planetarischer Nebel"
assert cat.type_label("XYZ") == "XYZ"  # Unbekannt -> Rohcode
print("[PASS] Typ-Labels ok")

print("=== 5. Overlay-Zeichnung (WCS auf M31) ===")
from astropy.wcs import WCS
from PIL import Image

w = WCS(naxis=2)
w.wcs.crpix = [500.5, 500.5]
w.wcs.cdelt = [-2.0 / 3600.0, 2.0 / 3600.0]
w.wcs.crval = [10.6848, 41.2691]
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]


class FakeTB:
    pass


tb = FakeTB()
tb._annotations_enabled = True
tb.working = np.zeros((1000, 1000), dtype=np.float32)


class Sol:
    pass


sol = Sol()
sol.wcs = w
tb.wcs_solution = sol
tb.status_callback = lambda msg: None

import gui.astro_toolbox as at

pil = Image.new("RGB", (800, 800), (10, 10, 20))
result = at.AstroToolboxWindow._draw_annotations(tb, pil)
arr = np.asarray(result)
highlight = int(((arr[..., 2].astype(int) > 150)
                 & (arr[..., 1].astype(int) > 120)).sum())
assert highlight > 50, f"keine Annotationen gezeichnet ({highlight} Pixel)"
print(f"[PASS] Overlay gezeichnet ({highlight} Markierungs-Pixel)")

print("=== 6. Inaktiv -> Bild unveraendert ===")
tb2 = FakeTB()
tb2._annotations_enabled = False
tb2.status_callback = lambda m: None
pil2 = Image.new("RGB", (800, 800), (10, 10, 20))
r2 = at.AstroToolboxWindow._draw_annotations(tb2, pil2)
assert np.array_equal(np.asarray(r2), np.asarray(pil2))
print("[PASS] inaktives Overlay laesst Bild unveraendert")

print("=== 7. Ohne WCS -> Bild unveraendert ===")
tb3 = FakeTB()
tb3._annotations_enabled = True
tb3.working = np.zeros((100, 100), dtype=np.float32)
tb3.wcs_solution = None
tb3.status_callback = lambda m: None
pil3 = Image.new("RGB", (200, 200), (10, 10, 20))
r3 = at.AstroToolboxWindow._draw_annotations(tb3, pil3)
assert np.array_equal(np.asarray(r3), np.asarray(pil3))
print("[PASS] ohne WCS unveraendert")

print("\nALLE DSO/ANNOTATIONS-TESTS BESTANDEN")
