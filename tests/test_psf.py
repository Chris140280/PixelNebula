"""Tests fuer die empirische PSF-Schaetzung und RL-Deconvolution mit PSF."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np

from core.astro_tools import AstroTools


def make_star_field(shape=(300, 300), stars=None, noise=0.01, seed=42, sigma=2.0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(0.05, noise, shape), 0, None).astype(np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for (x, y, b) in (stars or []):
        img += (b * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))).astype(np.float32)
    return img


print("=== 1. PSF-Schaetzung aus synthetischem Sternfeld ===")
img = make_star_field(stars=[(60, 70, 2.0), (150, 120, 3.0), (240, 200, 1.5),
                             (100, 240, 2.5), (200, 60, 1.8)])
psf = AstroTools.estimate_psf(img, fwhm=4.7, max_stars=10)
assert psf.ndim == 2 and psf.shape[0] % 2 == 1, "PSF muss 2D mit ungerader Kante sein"
assert abs(float(psf.sum()) - 1.0) < 1e-6, "PSF muss auf Summe 1 normiert sein"
cy, cx = np.unravel_index(np.argmax(psf), psf.shape)
assert abs(cy - psf.shape[0] // 2) <= 1 and abs(cx - psf.shape[1] // 2) <= 1, \
    "PSF-Maximum muss nahe der Mitte liegen"
print(f"[PASS] PSF {psf.shape}, Summe 1, Maximum bei ({cy},{cx})")

print("=== 2. RL-Deconvolution mit empirischer PSF ===")
out = AstroTools.deconvolve_rl(img, iterations=5, psf=psf)
assert out.shape == img.shape, "Ausgabeform falsch"
assert np.isfinite(out).all(), "Ausgabe enthaelt NaN/Inf"
print("[PASS] RL mit empirischer PSF laeuft")

print("=== 3. Rueckwaertskompatibilitaet: Gauß-PSF ===")
out2 = AstroTools.deconvolve_rl(img, psf_sigma=2.0, iterations=5)
assert out2.shape == img.shape and np.isfinite(out2).all()
print("[PASS] RL mit Gauß-PSF (alter Aufruf) laeuft")

print("=== 4. Fallback bei leerem Bild ===")
empty = np.zeros((50, 50), dtype=np.float32)
psf_fb = AstroTools.estimate_psf(empty, fwhm=3.0)
assert abs(float(psf_fb.sum()) - 1.0) < 1e-6, "Fallback-PSF nicht normiert"
print(f"[PASS] Fallback-PSF {psf_fb.shape} normiert")

print("=== 5. Ungueltige PSF -> Gauß-Fallback in deconvolve_rl ===")
out3 = AstroTools.deconvolve_rl(img, iterations=3, psf=np.zeros((5, 5)))
assert out3.shape == img.shape and np.isfinite(out3).all()
print("[PASS] Null-PSF faellt auf Gauß zurueck")

print("\nALLE PSF-TESTS BESTANDEN")
