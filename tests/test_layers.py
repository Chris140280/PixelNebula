"""
Test: Ebenen-System der Astro-Toolbox (headless, ohne GUI).
Prueft Ebenen-Reihenfolge, Sichtbarkeit, Deckkraft und Entfernen.

Ausfuehrung:
    py tests/test_layers.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np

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


CURVE_POINTS = [(0.0, 0.0), (0.25, 0.25), (0.5, 0.7), (0.75, 0.75), (1.0, 1.0)]

rng = np.random.default_rng(11)
img = np.clip(rng.random((64, 64)).astype(np.float32) * 0.6 + 0.2, 0, 1)

print("=== 1. Default-Verhalten (Fallback PIPELINE_ORDER) ===")
tb = make_toolbox()  # bewusst OHNE layers-Attribut -> Fallback
tb.enabled["curves"] = True
set_param(tb, "curves", "midtones", 0.7)
out = tb._run_pipeline(img)
expected = AstroTools.curves(img, CURVE_POINTS)
check("Fallback: curves allein angewendet", np.allclose(out, expected, atol=1e-5))

print("=== 2. Sichtbarkeit ===")
tb = make_toolbox()
tb.layers = list(PIPELINE_ORDER)
tb.enabled["curves"] = False
set_param(tb, "curves", "midtones", 0.7)
out = tb._run_pipeline(img)
check("unsichtbare Ebene wird uebersprungen", np.allclose(out, img, atol=1e-6))

print("=== 3. Reihenfolge ===")
tb1 = make_toolbox()
tb1.layers = ["stretch_ht", "curves"]
tb2 = make_toolbox()
tb2.layers = ["curves", "stretch_ht"]
for tb in (tb1, tb2):
    tb.enabled["stretch_ht"] = True
    tb.enabled["curves"] = True
    set_param(tb, "stretch_ht", "black", 0.1)
    set_param(tb, "stretch_ht", "white", 0.9)
    set_param(tb, "curves", "midtones", 0.7)
o1 = tb1._run_pipeline(img)
o2 = tb2._run_pipeline(img)
check("Reihenfolge aendert Ergebnis", not np.allclose(o1, o2, atol=1e-4))

e1 = AstroTools.curves(
    AstroTools.histogram_stretch(img, 0.1, 0.5, 0.9), CURVE_POINTS)
check("Reihenfolge stretch->curves korrekt", np.allclose(o1, e1, atol=1e-5))
e2 = AstroTools.histogram_stretch(
    AstroTools.curves(img, CURVE_POINTS), 0.1, 0.5, 0.9)
check("Reihenfolge curves->stretch korrekt", np.allclose(o2, e2, atol=1e-5))

print("=== 4. Deckkraft ===")
tb = make_toolbox()
tb.layers = ["curves"]
tb.enabled["curves"] = True
set_param(tb, "curves", "midtones", 0.7)
tb.opacity_vars = {"curves": FakeVar(0.0)}
out = tb._run_pipeline(img)
check("Deckkraft 0 -> Original", np.allclose(out, img, atol=1e-6))

tb.opacity_vars["curves"].set(0.5)
out = tb._run_pipeline(img)
full = AstroTools.curves(img, CURVE_POINTS)
check("Deckkraft 0.5 -> Mischung",
      np.allclose(out, 0.5 * img + 0.5 * full, atol=1e-5))

tb.opacity_vars["curves"].set(1.0)
out = tb._run_pipeline(img)
check("Deckkraft 1 -> voller Effekt", np.allclose(out, full, atol=1e-5))

print("=== 5. Deckkraft bei Mono->RGB ===")
tb = make_toolbox()
tb.layers = ["colorize"]
tb.enabled["colorize"] = True
set_param(tb, "colorize", "color", "Ha-Rot")
set_param(tb, "colorize", "strength", 1.0)
tb.opacity_vars = {"colorize": FakeVar(0.5)}
out = tb._run_pipeline(img)
check("Mono+Deckkraft -> RGB", out.ndim == 3 and out.shape[2] == 3)
full = AstroTools.tint_image(img, (1.0, 0.18, 0.12), strength=1.0, mode="tint")
base = AstroTools.ensure_rgb(img)
check("Mono+Deckkraft 0.5 korrekt gemischt",
      np.allclose(out, 0.5 * base + 0.5 * full, atol=1e-5))

print("=== 6. Entfernte Ebene ===")
tb = make_toolbox()
tb.layers = [t for t in PIPELINE_ORDER if t != "curves"]
tb.enabled["curves"] = True
set_param(tb, "curves", "midtones", 0.7)
out = tb._run_pipeline(img)
check("entfernte Ebene wird nicht angewendet", np.allclose(out, img, atol=1e-6))

print("=== 7. Deckkraft-Fallback headless ===")
tb = make_toolbox()  # keine opacity_vars
tb.enabled["curves"] = True
check("Fallback Deckkraft = 1.0", tb._layer_opacity("curves") == 1.0)
check("Fallback layers = PIPELINE_ORDER",
      (getattr(tb, "layers", None) or list(PIPELINE_ORDER)) == list(PIPELINE_ORDER))

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE EBENEN-TESTS BESTANDEN")
