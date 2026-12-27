"""
Test: HDR-Dynamikkompression (AstroTools.hdr_multiscale), Bildanalyse
(AstroTools.analyze_image) und Automatikmodus (Toolbox._auto_process).

Ausfuehrung:
    py tests/test_hdr_auto.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import cv2

from core.astro_tools import AstroTools
from gui.astro_toolbox import AstroToolboxWindow, TOOLS, PIPELINE_ORDER

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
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
    tb = AstroToolboxWindow.__new__(AstroToolboxWindow)
    tb.enabled = {t["id"]: False for t in TOOLS}
    tb.param_vars = {}
    tb.params = {}
    for t in TOOLS:
        tb.param_vars[t["id"]] = {}
        tb.params[t["id"]] = {}
        for p in t["params"]:
            key, ptype = p[0], p[2]
            if ptype == "slider":
                default = p[5]
            elif ptype == "option":
                default = p[4]
            else:
                default = p[3]
            tb.param_vars[t["id"]][key] = FakeVar(default)
            tb.params[t["id"]][key] = default
    tb.status_callback = lambda msg: None
    return tb


rng = np.random.default_rng(3)
H = W = 256
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

# Testbild: Hintergrund + kompakter heller Kern + ausgedehnter schwacher
# Halo + Stern + Rauschen (realistische HDR-Geometrie)
bg = 0.05
core = 0.8 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 14.0 ** 2))
halo = 0.06 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 60.0 ** 2))
star = 0.9 * np.exp(-((xx - 60) ** 2 + (yy - 200) ** 2) / (2 * 1.5 ** 2))
img = np.clip(bg + core + halo + star
              + rng.normal(0, 0.004, (H, W)), 0, None).astype(np.float32)

print("=== 1. HDR: Grundlagen ===")
out0 = AstroTools.hdr_multiscale(img, strength=0.0)
check("HDR strength=0 -> Identitaet", np.allclose(out0, img, atol=1e-6))

out = AstroTools.hdr_multiscale(img, strength=0.6, scale=16.0)
check("HDR: Form erhalten", out.shape == img.shape)

core_in = float(img[128, 128])
core_out = float(out[128, 128])
check("HDR: Nebelkern komprimiert", core_out < core_in * 0.75,
      f"({core_in:.3f} -> {core_out:.3f})")

# Sternpeak ueber lokalem Untergrund (Stern bei x=60, y=200)
def peak_over_local(a, x, y, r=10):
    return float(a[y, x]) - float(np.median(a[y - r:y + r, x - r:x + r]))

star_in = peak_over_local(img, 60, 200)
star_out = peak_over_local(out, 60, 200)
check("HDR: Sternpeak weitgehend erhalten (>75%)", star_out > 0.75 * star_in,
      f"({star_in:.3f} -> {star_out:.3f})")

# Feindetail-Energie (Hochfrequenz)
def hf_energy(a):
    return float(np.std(a - cv2.GaussianBlur(a, (0, 0), 2.0)))

e_in, e_out = hf_energy(img), hf_energy(out)
check("HDR: Feindetails erhalten (>70%)", e_out > 0.7 * e_in,
      f"({e_in:.4f} -> {e_out:.4f})")

bg_in = float(np.median(img[:40, :40]))
bg_out = float(np.median(out[:40, :40]))
check("HDR: Hintergrund nahezu konstant", abs(bg_out - bg_in) < 0.02,
      f"({bg_in:.4f} -> {bg_out:.4f})")

# RGB
rgb = np.stack([img, img * 0.9, img * 0.8], axis=2).astype(np.float32)
out_rgb = AstroTools.hdr_multiscale(rgb, strength=0.6, scale=16.0)
check("HDR: RGB Form erhalten", out_rgb.shape == rgb.shape)
check("HDR: RGB Kern komprimiert",
      float(out_rgb[128, 128, 0]) < float(rgb[128, 128, 0]) * 0.75)

print("=== 2. HDR + Stretch: Halo/Kern-Kontrast ===")
r = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)


def contrast_ratio(a):
    bg_level = float(np.median(a[r > 110]))
    core_level = float(np.median(a[r < 8]))
    halo_level = float(np.median(a[(r > 60) & (r < 80)]))
    return ((halo_level - bg_level)
            / max(core_level - bg_level, 1e-6))


stretch_only = AstroTools.histogram_stretch(img, 0.02, 0.10, 0.95)
hdr_then = AstroTools.histogram_stretch(
    AstroTools.hdr_multiscale(img, strength=0.8, scale=16.0),
    0.02, 0.10, 0.95)
r_only = contrast_ratio(stretch_only)
r_hdr = contrast_ratio(hdr_then)
check("HDR+Stretch: Halo/Kern-Kontrast verbessert", r_hdr > r_only * 1.15,
      f"({r_only:.3f} -> {r_hdr:.3f})")

print("=== 3. analyze_image ===")
H2 = W2 = 200
yy2, xx2 = np.mgrid[0:H2, 0:W2].astype(np.float32)
grad = 0.10 + 0.20 * (xx2 / W2)
im = grad + rng.normal(0, 0.01, (H2, W2)).astype(np.float32)
for _ in range(15):
    x = rng.uniform(20, W2 - 20)
    y = rng.uniform(20, H2 - 20)
    im += (0.5 * np.exp(-((xx2 - x) ** 2 + (yy2 - y) ** 2)
                        / (2 * 1.6 ** 2))).astype(np.float32)
im = np.clip(im, 0, None).astype(np.float32)

a = AstroTools.analyze_image(im)
check("Analyse: Hintergrund nahe Median", abs(a["background"] - 0.20) < 0.03,
      f"({a['background']:.3f})")
check("Analyse: Rauschen erkannt (MAD, gradientenrobust)",
      0.005 < a["noise"] < 0.02, f"({a['noise']:.4f})")
check("Analyse: Gradient erkannt", a["gradient"] is True,
      f"(span={a['gradient_span']:.3f})")
check("Analyse: Sterne gezaehlt", 10 <= a["n_stars"] <= 20,
      f"({a['n_stars']})")
check("Analyse: FWHM plausibel (Gradient blueht Second-Moment auf)",
      2.0 < a["fwhm"] < 8.0, f"({a['fwhm']:.2f})")
check("Analyse: mono erkannt", a["is_rgb"] is False)
check("Analyse: Dynamikumfang > 1", a["dynamic_range"] > 1.0,
      f"({a['dynamic_range']:.1f})")

flat = (np.full((100, 100), 0.2, dtype=np.float32)
        + rng.normal(0, 0.002, (100, 100))).astype(np.float32)
a2 = AstroTools.analyze_image(flat)
check("Analyse: kein Gradient bei ebener Flaeche", a2["gradient"] is False,
      f"(span={a2['gradient_span']:.4f})")

rgb_im = np.stack([im, im * 0.9, im * 0.8], axis=2).astype(np.float32)
a3 = AstroTools.analyze_image(rgb_im)
check("Analyse: RGB erkannt", a3["is_rgb"] is True)

print("=== 4. Automatikmodus (headless) ===")
# Bild mit Gradient + Rauschen + hellem Kern + Halo + Sternen
H3 = W3 = 256
yy3, xx3 = np.mgrid[0:H3, 0:W3].astype(np.float32)
img_auto = (0.05 + 0.20 * (xx3 / W3)
            + 0.7 * np.exp(-((xx3 - 128) ** 2 + (yy3 - 128) ** 2) / (2 * 30.0 ** 2))
            + 0.06 * np.exp(-((xx3 - 128) ** 2 + (yy3 - 128) ** 2) / (2 * 80.0 ** 2)))
for _ in range(10):
    x = rng.uniform(20, W3 - 20)
    y = rng.uniform(20, H3 - 20)
    img_auto += (0.5 * np.exp(-((xx3 - x) ** 2 + (yy3 - y) ** 2)
                              / (2 * 1.6 ** 2)))
img_auto = np.clip(img_auto + rng.normal(0, 0.015, (H3, W3)),
                   0, None).astype(np.float32)

tb = make_toolbox()
tb.working = img_auto
tb._auto_process()

check("Auto: Stretch immer aktiv", tb.enabled["stretch_ht"] is True)
check("Auto: Gradient aktiv (Verlauf vorhanden)", tb.enabled["gradient"] is True)
check("Auto: Denoise aktiv (Rauschen)", tb.enabled["denoise"] is True)
check("Auto: HDR aktiv (hoher Dynamikumfang)", tb.enabled["hdr"] is True)
check("Auto: Neutralize bei Mono inaktiv", tb.enabled["neutralize"] is False)
check("Auto: HDR-Werkzeug in TOOLS/PIPELINE", "hdr" in PIPELINE_ORDER
      and any(t["id"] == "hdr" for t in TOOLS))

a_auto = AstroTools.analyze_image(img_auto)
p = tb.param_vars["stretch_ht"]
exp_black = float(np.clip(a_auto["sky"] - 2.5 * a_auto["noise"], 0.0, 0.5))
exp_white = float(np.clip(a_auto["p999"] * 1.02, 0.5, 1.0))
check("Auto: Schwarzpunkt aus Statistik",
      abs(p["black"].get() - exp_black) < 1e-6,
      f"({p['black'].get():.4f} vs {exp_black:.4f})")
check("Auto: Weisspunkt am p99.9",
      abs(p["white"].get() - exp_white) < 1e-6,
      f"({p['white'].get():.4f} vs {exp_white:.4f})")

# Pipeline-Ergebnis plausibel
out_auto = tb._run_pipeline(img_auto)
check("Auto: Pipeline laeuft, endlich", np.all(np.isfinite(out_auto)))
check("Auto: Stretch hellt auf",
      float(np.median(out_auto)) > float(np.median(img_auto)),
      f"({float(np.median(img_auto)):.3f} -> {float(np.median(out_auto)):.3f})")


def large_scale_std(x):
    return float(np.std(cv2.GaussianBlur(x, (0, 0), 8.0)))


check("Auto: Grossstrukturen (Gradient/Kern) reduziert",
      large_scale_std(out_auto) < 0.8 * large_scale_std(img_auto),
      f"({large_scale_std(img_auto):.4f} -> {large_scale_std(out_auto):.4f})")

# RGB: Neutralize zusaetzlich
tb2 = make_toolbox()
tb2.working = np.stack([img_auto, img_auto * 0.95, img_auto * 1.05],
                       axis=2).astype(np.float32)
tb2._auto_process()
check("Auto RGB: Neutralize aktiv", tb2.enabled["neutralize"] is True)

# Sauberes flaches Bild: nur Stretch
tb3 = make_toolbox()
flat3 = np.clip(0.2 + rng.normal(0, 0.001, (150, 150)), 0, None).astype(np.float32)
tb3.working = flat3
tb3._auto_process()
others = [t for t in ("gradient", "denoise", "hdr", "neutralize")
          if tb3.enabled.get(t)]
check("Auto sauber: nur Stretch aktiv",
      tb3.enabled["stretch_ht"] is True and not others,
      f"(zusaetzlich aktiv: {others})")

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE HDR/AUTO-TESTS BESTANDEN")
