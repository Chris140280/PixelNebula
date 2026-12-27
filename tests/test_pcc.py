"""End-to-End-Test PCC: synthetischer Katalog + WCS + bekannter Farbstich."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import tempfile
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

from core.catalog import GaiaCatalog
from core.pcc import compute_pcc_gains, apply_gains

TMP = Path(tempfile.mkdtemp(prefix="pn_pcc_"))
rng = np.random.default_rng(7)

# --- Katalog: 60 Sterne um (ra0, dec0) mit variabler BP-RP-Farbe ---
ra0, dec0 = 56.75, 24.12
n = 60
ra = ra0 + rng.uniform(-0.25, 0.25, n)
dec = dec0 + rng.uniform(-0.25, 0.25, n)
mag = rng.uniform(9, 14, n).astype(np.float32)
bp_rp = rng.uniform(0.4, 1.6, n).astype(np.float32)

cat_path = str(TMP / "cat.npz")
GaiaCatalog.save(cat_path, ra, dec, mag, bp_rp=bp_rp)
cat = GaiaCatalog(cat_path)
assert cat.bp_rp is not None, "bp_rp fehlt im Katalog!"
print(f"Katalog: {len(cat)} Sterne, bp_rp vorhanden")

# --- WCS: TAN, 2 arcsec/px, 400x400 ---
W = H = 400
w = WCS(naxis=2)
w.wcs.crpix = [W / 2 + 0.5, H / 2 + 0.5]
w.wcs.cdelt = [-2.0 / 3600.0, 2.0 / 3600.0]
w.wcs.crval = [ra0, dec0]
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

# --- Bild rendern: instrumentelle Farbe linear in bp_rp ---
A_BG, B_BG = 0.55, 0.05
A_RG, B_RG = 0.35, -0.02
img = rng.normal(0.02, 0.004, (H, W, 3)).astype(np.float32)
img = np.clip(img, 0, None)

px, py = w.world_to_pixel_values(ra, dec)
yy, xx = np.mgrid[0:H, 0:W]
for i in range(n):
    x, y = float(px[i]), float(py[i])
    if not (5 < x < W - 5 and 5 < y < H - 5):
        continue
    bright = 10 ** (-0.4 * (float(mag[i]) - 9.0)) * 2.0 + 0.3
    f_g = bright
    f_b = f_g * 10 ** (-0.4 * (A_BG * float(bp_rp[i]) + B_BG))
    f_r = f_g * 10 ** (-0.4 * (A_RG * float(bp_rp[i]) + B_RG))
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    img[..., 0] += (f_r * g).astype(np.float32)
    img[..., 1] += (f_g * g).astype(np.float32)
    img[..., 2] += (f_b * g).astype(np.float32)

# --- Bekannter Farbstich ---
CAST_R, CAST_B = 0.8, 1.5
img[..., 0] *= CAST_R
img[..., 2] *= CAST_B

# --- PCC ---
result = compute_pcc_gains(img, w, cat, fwhm=3.0, max_stars=100)
gr, gg, gb = result["gains"]
c_white = result["white_reference"]
print(f"Detektiert: {result['n_detected']}, zugeordnet: {result['n_matched']}, "
      f"verwendet: {result['n_used']}")
print(f"Gaussian: R={gr:.4f} G={gg:.4f} B={gb:.4f}  (Weissreferenz BP-RP={c_white:.3f})")
print(f"Fit B-G: a={result['fit_bg'][0]:.4f} (wahr {A_BG}), rms={result['fit_bg'][2]:.4f}")
print(f"Fit R-G: a={result['fit_rg'][0]:.4f} (wahr {A_RG}), rms={result['fit_rg'][2]:.4f}")

assert result["n_used"] >= 10, "zu wenige Sterne verwendet"
# Steigungen sind kastunabhaengig und muessen die Wahrheit treffen
assert abs(result["fit_bg"][0] - A_BG) < 0.15, "Fit B-G Steigung falsch"
assert abs(result["fit_rg"][0] - A_RG) < 0.15, "Fit R-G Steigung falsch"

# Erwartete Gains aus der PCC-Definition:
# g_K/g_G = 10^(0.4 * wahr_Farbe(c_white)) / CAST_K, danach mean-normiert
raw = np.array([
    10 ** (0.4 * (A_RG * c_white + B_RG)) / CAST_R,
    1.0,
    10 ** (0.4 * (A_BG * c_white + B_BG)) / CAST_B,
])
expected = raw / raw.mean()
print(f"Erwartete Gains: R={expected[0]:.4f} G={expected[1]:.4f} B={expected[2]:.4f}")
assert abs(gr - expected[0]) < 0.12, f"R-Gain falsch: {gr:.4f} vs {expected[0]:.4f}"
assert abs(gb - expected[2]) < 0.12, f"B-Gain falsch: {gb:.4f} vs {expected[2]:.4f}"

# --- Selbstkonsistenz: nach Korrektur muessen erneute Gains ~ (1,1,1) sein ---
out = apply_gains(img, (gr, gg, gb))
result2 = compute_pcc_gains(out, w, cat, fwhm=3.0, max_stars=100,
                            white_reference=c_white)
gr2, gg2, gb2 = result2["gains"]
print(f"Gains nach Korrektur: R={gr2:.4f} G={gg2:.4f} B={gb2:.4f}")
assert abs(gr2 - 1.0) < 0.08, "R nach Korrektur nicht neutral"
assert abs(gg2 - 1.0) < 0.08, "G nach Korrektur nicht neutral"
assert abs(gb2 - 1.0) < 0.08, "B nach Korrektur nicht neutral"

# --- apply_gains Grundproperties ---
same = apply_gains(img, (1.0, 1.0, 1.0))
assert np.allclose(same, img, atol=1e-6), "Gain (1,1,1) veraendert das Bild!"
half = apply_gains(img, (2.0, 1.0, 1.0), mix=0.5)
assert np.allclose(half[..., 0], img[..., 0] * 1.5, atol=1e-5), "Mix falsch"
gray = np.zeros((10, 10), dtype=np.float32)
assert apply_gains(gray, (2, 2, 2)).shape == gray.shape, "Graubild muss unveraendert bleiben"

# --- Fehlerfall: Katalog ohne bp_rp (Format v1) ---
cat_path_v1 = str(TMP / "cat_v1.npz")
GaiaCatalog.save(cat_path_v1, ra, dec, mag)  # ohne bp_rp
cat_v1 = GaiaCatalog(cat_path_v1)
assert cat_v1.bp_rp is None
try:
    compute_pcc_gains(img, w, cat_v1)
    raise AssertionError("haette ValueError erwartet")
except ValueError as e:
    print(f"ValueError bei v1-Katalog korrekt ausgeloest")

# --- Fehlerfall: keine WCS ---
try:
    compute_pcc_gains(img, None, cat)
    raise AssertionError("haette ValueError erwartet")
except ValueError:
    print("ValueError bei fehlender WCS korrekt ausgeloest")

print("\nALLE PCC-TESTS BESTANDEN")
