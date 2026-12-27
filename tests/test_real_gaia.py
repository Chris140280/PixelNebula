"""
Realdaten-Validierung: echter Gaia-DR3-Kegelausschnitt (TAP-Download),
synthetisches Bild aus den echten Katalogsternen gerendert, dann Solve.
Benötigt Internetverbindung zum ESA-Gaia-Archiv.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import os as _os
if _os.environ.get("PN_ONLINE") != "1":
    print("SKIP: Online-Test — mit PN_ONLINE=1 aktivieren")
    sys.exit(0)


import math
import tempfile
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

from core.catalog import GaiaCatalog
from core.platesolver import solve, tangent_plane

TMP = Path(tempfile.mkdtemp(prefix="pn_realgaia_"))
RA_C, DEC_C = 56.75, 24.12   # Plejaden-Region (sternreich)
SCALE = 2.5                  # arcsec/px
W, H = 1000, 800

print("Lade echten Gaia-Kegel (r=0.8 deg, G<13) ...", flush=True)
cat_path = str(TMP / "gaia_pleiades.npz")
GaiaCatalog.build(cat_path, mag_limit=13.0, cone=(RA_C, DEC_C, 0.8),
                  dec_band_deg=180.0,
                  log_cb=lambda m: print("  " + m, flush=True))
cat = GaiaCatalog(cat_path)
print(f"Katalog: {len(cat)} Sterne", flush=True)

# Wahres WCS (Standard-Orientierung)
truth = WCS(naxis=2)
truth.wcs.crpix = [W / 2.0 + 0.5, H / 2.0 + 0.5]
truth.wcs.crval = [RA_C, DEC_C]
truth.wcs.cdelt = [-SCALE / 3600.0, -SCALE / 3600.0]
truth.wcs.ctype = ["RA---TAN", "DEC--TAN"]

# Bild aus echten Katalogsternen rendern
q = cat.cone_query(RA_C, DEC_C, 0.8)
px, py = truth.world_to_pixel_values(q["ra"], q["dec"])
rng = np.random.default_rng(5)
img = np.full((H, W), 0.05, dtype=np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
amp = np.clip(0.5 * np.power(10.0, -0.4 * (q["mag"] - 11.0)), 0.02, 0.95)
n = 0
for x, y, a in zip(px, py, amp):
    if not (8 <= x < W - 8 and 8 <= y < H - 8):
        continue
    img += (a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
    n += 1
img += rng.normal(0, 0.008, (H, W)).astype(np.float32)
img = np.clip(img, 0, None).astype(np.float32)
print(f"Bild gerendert: {n} echte Gaia-Sterne", flush=True)

# Solve mit gestoerschinem Hinweis
res = solve(img, cat,
            ra_hint=RA_C + 0.01, dec_hint=DEC_C - 0.008,
            scale_hint_arcsec_px=SCALE * 1.04,
            rotation_hint_deg=2.0,
            epoch=2025.9,
            search_radius_px=150.0,
            detection_fwhm=3.5,
            min_matches=10,
            progress_cb=lambda f, m: print(f"  [{f:.0%}] {m}", flush=True))

print()
print(res.summary())
print()
ok = res.success
d_ra = abs(res.center_ra - RA_C) * math.cos(math.radians(DEC_C)) * 3600 if ok else 9e9
d_dec = abs(res.center_dec - DEC_C) * 3600 if ok else 9e9
print(f"Zentrum-Dev: dRA={d_ra:.2f}\" dDec={d_dec:.2f}\"")
print(f"Maßstab: {res.scale_arcsec_px:.4f} vs {SCALE}")
print(f"ERGEBNIS: {'BESTANDEN' if ok and max(d_ra, d_dec) < 20 and abs(res.scale_arcsec_px - SCALE) / SCALE < 0.01 else 'FEHLGESCHLAGEN'}")
sys.exit(0 if ok and max(d_ra, d_dec) < 20 else 1)
