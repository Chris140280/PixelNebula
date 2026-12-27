"""
Test: Selektive Masken (brightness_mask, apply_mask) und maskenbasierte
Farbwerkzeuge in der Toolbox (Sterne / Helligkeit / Manuell, invertierbar).

Ausfuehrung:
    py tests/test_selective.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np

from core.astro_tools import AstroTools
from gui.astro_toolbox import AstroToolboxWindow, TOOLS, PIPELINE_ORDER, MASKABLE_TOOLS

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


rng = np.random.default_rng(5)

print("=== 1. brightness_mask ===")
grad = np.linspace(0, 1, 256, dtype=np.float32)[None, :].repeat(64, axis=0)
m = AstroTools.brightness_mask(grad, lo=0.4, hi=0.6)
check("Unterhalb lo -> 0", float(m[:, :100].max()) == 0.0)
check("Oberhalb hi -> 1", float(m[:, 160:].min()) == 1.0)
check("Monoton steigend", bool(np.all(np.diff(m[0]) >= -1e-6)))
check("Mittelpunkt ~0.5 (Smoothstep)", abs(float(m[0, 128]) - 0.5) < 0.06,
      f"({float(m[0, 128]):.3f})")
check("Form 2D", m.shape == (64, 256) and m.dtype == np.float32)
rgb_grad = np.stack([grad, grad * 0.5, grad * 0.25], axis=2)
m_rgb = AstroTools.brightness_mask(rgb_grad, lo=0.4, hi=0.6)
check("RGB-Eingabe funktioniert", m_rgb.shape == (64, 256))

print("=== 2. apply_mask ===")
base = np.full((50, 50), 0.2, dtype=np.float32)
adj = np.full((50, 50), 0.8, dtype=np.float32)
mask = np.zeros((50, 50), dtype=np.float32)
mask[10:20, 10:20] = 1.0
out = AstroTools.apply_mask(base, adj, mask)
check("Innen = adjusted", abs(float(out[15, 15]) - 0.8) < 1e-6)
check("Aussen = base", abs(float(out[0, 0]) - 0.2) < 1e-6)
out_i = AstroTools.apply_mask(base, adj, mask, invert=True)
check("Invertiert: innen = base", abs(float(out_i[15, 15]) - 0.2) < 1e-6)
check("Invertiert: aussen = adjusted", abs(float(out_i[0, 0]) - 0.8) < 1e-6)
out_s = AstroTools.apply_mask(base, adj, mask, strength=0.5)
check("Strength 0.5: innen = 0.5", abs(float(out_s[15, 15]) - 0.5) < 1e-6)
small = np.ones((25, 25), dtype=np.float32)
out_r = AstroTools.apply_mask(base, adj, small)
check("Maske andere Groesse -> skaliert", np.allclose(out_r, 0.8, atol=1e-5))
adj_rgb = np.stack([adj, adj * 0.5, adj * 0.25], axis=2)
out_m = AstroTools.apply_mask(base, adj_rgb, mask)
check("Mono base + RGB adjusted -> RGB", out_m.ndim == 3 and out_m.shape == (50, 50, 3))
check("Mono base + RGB: aussen repliziert",
      np.allclose(out_m[0, 0], [0.2, 0.2, 0.2], atol=1e-6))
base_rgb = np.stack([base, base, base], axis=2)
out_m2 = AstroTools.apply_mask(base_rgb, adj, mask)
check("RGB base + Mono adjusted -> RGB", out_m2.ndim == 3)

print("=== 3. Synthetisches Astro-Bild ===")
H = W = 256
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
nebula = 0.15 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 40.0 ** 2))
img = 0.05 + nebula
star_pos = [(60, 200), (200, 60), (90, 90), (210, 210), (40, 40), (220, 130)]
for sx, sy in star_pos:
    img = img + 0.8 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.5 ** 2))
img = np.clip(img + rng.normal(0, 0.004, (H, W)), 0, None).astype(np.float32)

sm = AstroTools.star_mask(img, radius=6.0, softness=1.5)
check("Stern-Maske: Maximum an Sternposition",
      float(sm[200, 60]) > 0.9, f"({float(sm[200, 60]):.3f})")
check("Stern-Maske: Hintergrund (Ecke) = 0",
      float(sm[0:15, 0:15].max()) == 0.0)

colored = AstroTools.tint_image(img, (1.0, 0.18, 0.12), strength=1.0, mode='tint')
sel = AstroTools.apply_mask(img, colored, sm)
check("Selektiv: Ecke unveraendert",
      np.allclose(sel[0:15, 0:15, 1], img[0:15, 0:15], atol=1e-4))
check("Selektiv: Stern eingefärbt (G-Kanal reduziert)",
      float(sel[200, 60, 1]) < float(img[200, 60]) * 0.5,
      f"({float(img[200, 60]):.3f} -> {float(sel[200, 60, 1]):.3f})")
sel_inv = AstroTools.apply_mask(img, colored, sm, invert=True)
full = sm >= 0.999  # Kern-Plateau der Stern-Maske (d <= softness)
check("Invertiert: Sternkern (Maske=1) unveraendert",
      int(full.sum()) > 0
      and np.allclose(sel_inv[..., 1][full], img[full], atol=1e-4),
      f"({int(full.sum())} Pixel)")
check("Invertiert: Zentrum exakt unveraendert",
      abs(float(sel_inv[200, 60, 1]) - float(img[200, 60])) < 1e-4)
check("Invertiert: Ecke eingefärbt",
      float(sel_inv[5, 5, 1]) < float(img[5, 5]) * 0.5)

print("=== 4. Toolbox: maskenbasierte Farbwerkzeuge (headless) ===")
for tid in ("astro_filter", "channel_mixer", "colorize", "hdr", "curves"):
    keys = [p[0] for p in next(t for t in TOOLS if t["id"] == tid)["params"]]
    check(f"{tid}: Masken-Parameter vorhanden",
          "use_mask" in keys and "mask_source" in keys and "mask_invert" in keys)

tb = make_toolbox()
tb.working = img
tb.mask_config = {"star_radius": 6.0, "star_softness": 1.5,
                  "bright_lo": 0.30, "bright_hi": 0.50, "manual_soft": 0.0}
tb.user_mask = None
tb.enabled["colorize"] = True
pv = tb.param_vars["colorize"]
pv["color"].set("Ha-Rot")
pv["use_mask"].set(True)

# 4a. Quelle: Sterne
pv["mask_source"].set("Sterne")
out = tb._run_pipeline(img)
check("Sterne-Quelle: RGB-Ergebnis", out.ndim == 3 and out.shape == (H, W, 3))
check("Sterne-Quelle: Ecke unveraendert",
      np.allclose(out[0:15, 0:15, 1], img[0:15, 0:15], atol=1e-4))
check("Sterne-Quelle: Stern eingefärbt",
      float(out[200, 60, 1]) < float(img[200, 60]) * 0.5)

# 4b. Quelle: Helligkeit
pv["mask_source"].set("Helligkeit")
out2 = tb._run_pipeline(img)
check("Helligkeit: Ecke unveraendert (dunkel)",
      np.allclose(out2[0:15, 0:15, 1], img[0:15, 0:15], atol=1e-4))
check("Helligkeit: Stern eingefärbt (hell)",
      float(out2[200, 60, 1]) < float(img[200, 60]) * 0.5)

# 4c. Quelle: Manuell (Rechteck um den Nebel)
manual = np.zeros((H, W), dtype=np.float32)
manual[100:160, 100:160] = 1.0
tb.user_mask = manual
pv["mask_source"].set("Manuell")
out3 = tb._run_pipeline(img)
check("Manuell: innerhalb Rechteck eingefärbt",
      float(out3[128, 128, 1]) < float(img[128, 128]) * 0.5,
      f"({float(img[128, 128]):.3f} -> {float(out3[128, 128, 1]):.3f})")
check("Manuell: Stern ausserhalb unveraendert",
      np.allclose(out3[195:206, 55:66, 1], img[195:206, 55:66], atol=1e-4))

# 4d. Invertiert
pv["mask_invert"].set(True)
out4 = tb._run_pipeline(img)
check("Invertiert: innerhalb unveraendert",
      np.allclose(out4[128, 128, 1], img[128, 128], atol=1e-4))
check("Invertiert: Stern ausserhalb eingefärbt",
      float(out4[200, 60, 1]) < float(img[200, 60]) * 0.5)
pv["mask_invert"].set(False)

# 4e. use_mask aus -> ganze Bild flaechenhaft eingefärbt
pv["use_mask"].set(False)
out5 = tb._run_pipeline(img)
check("Ohne Maske: Ecke eingefärbt",
      float(out5[5, 5, 1]) < float(img[5, 5]) * 0.5)

# 4f. Snapshot-Pfad (Worker) mit Maske
pv["use_mask"].set(True)
pv["mask_source"].set("Manuell")
state = tb._snapshot_params()
out6 = tb._run_pipeline(img, state)
out6b = tb._run_pipeline(img)
check("Snapshot-Pfad: gleiches Ergebnis wie Direktlauf",
      np.allclose(out6, out6b, atol=1e-5))

# 4g. HDR mit Maske (nur Nebel komprimieren, Sterne schuetzen)
tb2 = make_toolbox()
tb2.working = img
tb2.mask_config = dict(tb.mask_config)
tb2.user_mask = manual
tb2.enabled["hdr"] = True
tb2.param_vars["hdr"]["strength"].set(0.8)
tb2.param_vars["hdr"]["scale"].set(16)
tb2.param_vars["hdr"]["use_mask"].set(True)
tb2.param_vars["hdr"]["mask_source"].set("Manuell")
out7 = tb2._run_pipeline(img)
check("HDR mit Maske: laeuft, endlich", np.all(np.isfinite(out7)))
check("HDR mit Maske: Sternpeak erhalten",
      abs(float(out7[200, 60]) - float(img[200, 60])) < 0.05,
      f"({float(img[200, 60]):.3f} -> {float(out7[200, 60]):.3f})")

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE SELEKTIV-TESTS BESTANDEN")
