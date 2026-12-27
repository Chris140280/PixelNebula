"""
Test: Astro-Toolbox Pipeline (headless, ohne GUI).
Prueft _run_pipeline und _save_array der AstroToolboxWindow.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
from pathlib import Path
import tempfile

from gui.astro_toolbox import AstroToolboxWindow, TOOLS

rng = np.random.default_rng(99)
FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


class FakeVar:
    def __init__(self, v):
        self.v = v
    def get(self):
        return self.v
    def set(self, v):
        self.v = v


def make_toolbox():
    """Erzeugt eine GUI-less Instanz mit Default-Parametern"""
    tb = AstroToolboxWindow.__new__(AstroToolboxWindow)
    tb.enabled = {t["id"]: False for t in TOOLS}
    tb.param_vars = {}
    for t in TOOLS:
        tb.param_vars[t["id"]] = {}
        for p in t["params"]:
            key, ptype = p[0], p[2]
            if ptype == "slider":
                default = p[5]
            elif ptype == "option":
                default = p[4]
            else:
                default = p[3]
            tb.param_vars[t["id"]][key] = FakeVar(default)
    return tb


def set_param(tb, tid, key, value):
    tb.param_vars[tid][key].set(value)


def make_image(rgb=True, size=220):
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 0.08 + 0.10 * (xx / W) + 0.05 * (yy / H)  # Gradient
    img = base.copy()
    # Sterne
    for _ in range(40):
        x, y = rng.uniform(15, W - 15), rng.uniform(15, H - 15)
        f = rng.uniform(0.3, 1.5)
        ix, iy = int(x), int(y)
        gy, gx = np.mgrid[iy - 4:iy + 5, ix - 4:ix + 5]
        img[iy - 4:iy + 5, ix - 4:ix + 5] += f * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 1.5 ** 2))
    # Nebel-Fleck
    r2 = (xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2
    img += 0.25 * np.exp(-r2 / (2 * 30.0 ** 2))
    img += rng.normal(0, 0.01, (H, W)).astype(np.float32)
    img = np.clip(img, 0, None).astype(np.float32)
    if rgb:
        img = np.stack([img * 1.1, img * 1.0, img * 0.85], axis=2).astype(np.float32)
    return img


print("=== 1. Einzelne Werkzeuge ===")
img2d = make_image(rgb=False)
img_rgb = make_image(rgb=True)

# Gradient (auf sterfreiem Gradientenbild gemessen)
tb = make_toolbox()
tb.enabled["gradient"] = True
yy, xx = np.mgrid[0:220, 0:220].astype(np.float32)
grad_img = (0.05 + 0.25 * (xx / 220) + 0.15 * (yy / 220)
            + rng.normal(0, 0.005, (220, 220))).astype(np.float32)
out = tb._run_pipeline(grad_img)
std_in = float(grad_img.std())
std_out = float(out.std())
check("gradient: Hintergrund-Struktur reduziert", std_out < std_in * 0.5,
      f"({std_in:.4f} -> {std_out:.4f})")

# Denoise NLM (auf sterfreier Rauschflaeche gemessen)
from scipy import ndimage
tb = make_toolbox()
tb.enabled["denoise"] = True
set_param(tb, "denoise", "method", "nlm")
set_param(tb, "denoise", "strength", 0.7)
noise_img = (0.1 + rng.normal(0, 0.01, (220, 220))).astype(np.float32)
out = tb._run_pipeline(noise_img)
noise_in = float((noise_img - ndimage.gaussian_filter(noise_img, 2.0)).std())
noise_out = float((out - ndimage.gaussian_filter(out, 2.0)).std())
check("denoise(nlm): Rauschen reduziert", noise_out < noise_in * 0.5,
      f"({noise_in:.4f} -> {noise_out:.4f})")

# Denoise bilateral + multiscale (Smoke)
for method in ("bilateral", "multiscale"):
    tb = make_toolbox()
    tb.enabled["denoise"] = True
    set_param(tb, "denoise", "method", method)
    out = tb._run_pipeline(img2d)
    check(f"denoise({method}): laeuft, Form erhalten", out.shape == img2d.shape and np.isfinite(out).all())

# Deconvolution
tb = make_toolbox()
tb.enabled["deconvolve"] = True
set_param(tb, "deconvolve", "iterations", 5)
out = tb._run_pipeline(img2d)
check("deconvolve: laeuft, Form erhalten", out.shape == img2d.shape and np.isfinite(out).all())

# Unsharp
tb = make_toolbox()
tb.enabled["unsharp"] = True
set_param(tb, "unsharp", "protect", False)
set_param(tb, "unsharp", "amount", 1.5)
out = tb._run_pipeline(img2d)
check("unsharp: Peak erhoeht", float(out.max()) > float(img2d.max()),
      f"({float(img2d.max()):.3f} -> {float(out.max()):.3f})")

# Unsharp mit Sternschutz
tb = make_toolbox()
tb.enabled["unsharp"] = True
set_param(tb, "unsharp", "protect", True)
out = tb._run_pipeline(img2d)
check("unsharp(protect): laeuft", out.shape == img2d.shape and np.isfinite(out).all())

# CLAHE
tb = make_toolbox()
tb.enabled["clahe"] = True
out = tb._run_pipeline(img2d)
dark = img2d[150:200, 150:200]
dark_out = out[150:200, 150:200]
check("clahe: lokaler Kontrast steigt", float(dark_out.std()) > float(dark.std()),
      f"({float(dark.std()):.4f} -> {float(dark_out.std()):.4f})")

# Sterne reduzieren
tb = make_toolbox()
tb.enabled["stars"] = True
set_param(tb, "stars", "amount", 0.9)
out = tb._run_pipeline(img2d)
check("stars: Stern-Peak reduziert", float(out.max()) < float(img2d.max()) * 0.9,
      f"({float(img2d.max()):.3f} -> {float(out.max()):.3f})")

# Saettigung (RGB)
tb = make_toolbox()
tb.enabled["saturation"] = True
set_param(tb, "saturation", "factor", 2.0)
out = tb._run_pipeline(img_rgb)
sat_in = float((img_rgb.max(axis=2) - img_rgb.min(axis=2)).mean())
sat_out = float((out.max(axis=2) - out.min(axis=2)).mean())
check("saturation: Farbabstand vergroessert", sat_out > sat_in * 1.3,
      f"({sat_in:.4f} -> {sat_out:.4f})")

# SCNR (RGB)
tb = make_toolbox()
tb.enabled["scnr"] = True
set_param(tb, "scnr", "amount", 1.0)
green_img = img_rgb.copy()
green_img[:, :, 1] *= 1.5  # Gruenstich
out = tb._run_pipeline(green_img)
g_in = float(green_img[:, :, 1].mean() - (green_img[:, :, 0].mean() + green_img[:, :, 2].mean()) / 2)
g_out = float(out[:, :, 1].mean() - (out[:, :, 0].mean() + out[:, :, 2].mean()) / 2)
check("scnr: Gruenstich reduziert", g_out < g_in,
      f"({g_in:.4f} -> {g_out:.4f})")

# Neutralize (RGB)
tb = make_toolbox()
tb.enabled["neutralize"] = True
out = tb._run_pipeline(img_rgb)
meds = [float(np.median(out[:, :, c])) for c in range(3)]
check("neutralize: Kanal-Mediane angeglichen", max(meds) - min(meds) < 0.02,
      f"({['%.3f' % m for m in meds]})")

# Kurven
tb = make_toolbox()
tb.enabled["curves"] = True
set_param(tb, "curves", "midtones", 0.8)
out = tb._run_pipeline(img2d)
# Probe-Pixel mit Eingangswert nahe 0.5 (Stuetzstelle der Kurve)
flat_in = img2d.ravel()
probe_idx = int(np.argmin(np.abs(flat_in - 0.5)))
probe_in = float(flat_in[probe_idx])
probe_out = float(out.ravel()[probe_idx])
check("curves: Mittelton auf Zielwert abgebildet", abs(probe_out - 0.8) < 0.06,
      f"({probe_in:.3f} -> {probe_out:.3f}, Ziel 0.8)")

# Stretch HT
tb = make_toolbox()
tb.enabled["stretch_ht"] = True
set_param(tb, "stretch_ht", "black", 0.1)
set_param(tb, "stretch_ht", "white", 0.6)
out = tb._run_pipeline(img2d)
check("stretch_ht: Ausgabe 0..1", out.min() >= 0.0 and out.max() <= 1.0)
check("stretch_ht: Schwarzpunkt wirkt", float(out.min()) <= 0.001)

# Stretch Arcsinh
tb = make_toolbox()
tb.enabled["stretch_asinh"] = True
set_param(tb, "stretch_asinh", "factor", 20.0)
out = tb._run_pipeline(img2d)
check("stretch_asinh: Ausgabe 0..1", out.min() >= 0.0 and out.max() <= 1.0)
sorted_idx = np.argsort(img2d.ravel())[::50]
flat_in = img2d.ravel()[sorted_idx]
flat_out = out.ravel()[sorted_idx]
check("stretch_asinh: monoton", bool(np.all(np.diff(flat_out) >= -1e-6)))

print()
print("=== 2. Kombinierte Pipeline ===")
tb = make_toolbox()
for tid in ("gradient", "denoise", "unsharp", "stretch_asinh"):
    tb.enabled[tid] = True
set_param(tb, "denoise", "method", "multiscale")
out = tb._run_pipeline(img_rgb)
check("Kombiniert: Form erhalten", out.shape == img_rgb.shape)
check("Kombiniert: endlich und 0..1", bool(np.isfinite(out).all()) and out.min() >= 0.0 and out.max() <= 1.0)

print()
print("=== 3. Speichern (Roundtrip) ===")
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    # 2D TIFF
    p = tmp / "test2d.tiff"
    ok = tb._save_array(img2d, str(p))
    check("save 2D TIFF", ok and p.exists())
    from core.image_loader import ImageLoader
    back, _ = ImageLoader.load_image(str(p))
    check("save 2D TIFF Roundtrip", back.shape == img2d.shape,
          f"({back.shape} vs {img2d.shape})")
    # RGB TIFF
    p = tmp / "test_rgb.tiff"
    ok = tb._save_array(img_rgb, str(p))
    back, _ = ImageLoader.load_image(str(p), preserve_color=True)
    check("save RGB TIFF Roundtrip", ok and back.shape == img_rgb.shape,
          f"({back.shape} vs {img_rgb.shape})")
    # RGB PNG
    p = tmp / "test_rgb.png"
    ok = tb._save_array(img_rgb, str(p))
    check("save RGB PNG", ok and p.exists())
    # 2D FITS
    p = tmp / "test2d.fits"
    ok = tb._save_array(img2d, str(p))
    back, _ = ImageLoader.load_image(str(p))
    check("save 2D FITS Roundtrip", ok and back.shape == img2d.shape)
    # RGB FITS
    p = tmp / "test_rgb.fits"
    ok = tb._save_array(img_rgb, str(p))
    back, _ = ImageLoader.load_image(str(p), preserve_color=True)
    check("save RGB FITS Roundtrip", ok and back.shape == img_rgb.shape,
          f"({back.shape} vs {img_rgb.shape})")

print()
print("=== 4. Downscale ===")
big = make_image(rgb=False, size=1200)
small = AstroToolboxWindow._downscale(big)
check("downscale: max Kantenlaenge <= 820", max(small.shape) <= 820,
      f"({small.shape})")
small2 = AstroToolboxWindow._downscale(img2d)
check("downscale: kleine Bilder unveraendert", small2.shape == img2d.shape)

print()
print("=== Ergebnis ===")
if FAILURES:
    print(f"{len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ALLE TOOLBOX-TESTS BESTANDEN")
