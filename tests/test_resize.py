"""
Test: Resize-Werkzeug (AstroTools.resize_image + Toolbox-Integration).

Ausfuehrung:
    py tests/test_resize.py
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


rng = np.random.default_rng(11)
yy, xx = np.mgrid[0:200, 0:300].astype(np.float32)
img = (0.5 + 0.3 * np.sin(xx / 20.0) * np.cos(yy / 25.0)).astype(np.float32)

print("=== 1. resize_image: Grundlagen ===")
up = AstroTools.resize_image(img, 200, 'lanczos')
check("Upscale 200%: Form", up.shape == (400, 600), f"({up.shape})")
check("Upscale: dtype float32", up.dtype == np.float32)
same = AstroTools.resize_image(img, 100)
check("100%: Form erhalten", same.shape == img.shape)
check("100%: eigene Kopie", not np.shares_memory(same, img))
down = AstroTools.resize_image(img, 50, 'bicubic')
check("Downscale 50%: Form", down.shape == (100, 150), f"({down.shape})")

print("=== 2. resize_image: Methoden ===")
const = np.full((120, 80), 0.42, dtype=np.float32)
for m in ('lanczos', 'bicubic', 'bilinear', 'nearest'):
    o = AstroTools.resize_image(const, 250, m)
    check(f"Konstant Bild 250% bleibt konstant ({m})",
          o.shape == (300, 200) and np.allclose(o, 0.42, atol=1e-5))
    o2 = AstroTools.resize_image(const, 40, m)
    check(f"Konstant Bild 40% bleibt konstant ({m})",
          o2.shape == (48, 32) and np.allclose(o2, 0.42, atol=1e-5))

step = ((np.indices((100, 100))[0] // 10) % 2).astype(np.float32)
n_up = AstroTools.resize_image(step, 200, 'nearest')
check("Nearest 200%: 2x2-Bloecke",
      n_up.shape == (200, 200)
      and n_up[0, 0] == step[0, 0] and n_up[1, 1] == step[0, 0]
      and n_up[2, 2] == step[1, 1] and n_up[20, 20] == step[10, 10])

print("=== 3. resize_image: RGB und Rauschen ===")
rgb = np.stack([img, img * 0.5, img * 0.25], axis=2).astype(np.float32)
o_rgb = AstroTools.resize_image(rgb, 150, 'lanczos')
check("RGB 150%: Form", o_rgb.shape == (300, 450, 3), f"({o_rgb.shape})")
check("RGB: Kanalverhaeltnis erhalten",
      np.allclose(o_rgb[..., 1], o_rgb[..., 0] * 0.5, atol=0.02))

noise = rng.normal(0, 1, (400, 400)).astype(np.float32)
d = AstroTools.resize_image(noise, 25, 'bilinear')
check("Downscale 25%: Rausch-Std stark reduziert (Anti-Aliasing)",
      float(d.std()) < 0.35, f"(std={d.std():.3f})")

tiny = AstroTools.resize_image(img, 10, 'lanczos')
check("10%: funktioniert", tiny.shape == (20, 30), f"({tiny.shape})")
big = AstroTools.resize_image(img, 400, 'bilinear')
check("400%: funktioniert", big.shape == (800, 1200), f"({big.shape})")

print("=== 4. Toolbox: Resize-Werkzeug ===")
check("resize in TOOLS", any(t["id"] == "resize" for t in TOOLS))
check("resize in PIPELINE_ORDER", "resize" in PIPELINE_ORDER)
check("resize ist letztes Pipeline-Element", PIPELINE_ORDER[-1] == "resize")
check("Werkzeuge gesamt", len(TOOLS) == len(PIPELINE_ORDER), f"({len(TOOLS)})")

tb = make_toolbox()
tb.working = img
tb.enabled["resize"] = True
tb.param_vars["resize"]["percent"].set(50)
tb.param_vars["resize"]["method"].set("lanczos")
out = tb._run_pipeline(img)
check("Pipeline: Ausgabe halbiert", out.shape == (100, 150), f"({out.shape})")

tb.opacity_vars = {"resize": FakeVar(0.5)}
out2 = tb._run_pipeline(img)
check("Deckkraft 50% + Resize: kein Crash, Form stimmt",
      out2.shape == (100, 150), f"({out2.shape})")

tb2 = make_toolbox()
tb2.working = img
tb2.enabled["resize"] = True
tb2.enabled["colorize"] = True
tb2.param_vars["resize"]["percent"].set(50)
tb2.layers = (["resize", "colorize"]
              + [t for t in PIPELINE_ORDER if t not in ("resize", "colorize")])
out3 = tb2._run_pipeline(img)
check("Resize vor Colorize (Reihenfolge getauscht): laeuft",
      out3.shape == (100, 150, 3) and np.all(np.isfinite(out3)),
      f"({out3.shape})")

state = tb._snapshot_params()
check("Snapshot enthaelt Masken-Block", "mask" in state)
out4 = tb._run_pipeline(img, state)
check("Snapshot-Pfad (Worker): Resize aktiv", out4.shape == (100, 150),
      f"({out4.shape})")

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE RESIZE-TESTS BESTANDEN")
