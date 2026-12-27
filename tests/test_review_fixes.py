"""
Regressionstests fuer die Review-Fixes (Busy-Guards, Generationszaehler,
try/finally, WCS-Beim-Speichern, Masken-Aufloesung, Kern-Kleinigkeiten).

Ausfuehrung:
    py tests/test_review_fixes.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import os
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


class FakeWindow:
    def after(self, ms, fn=None):
        return "job"
    def after_cancel(self, job):
        pass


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
    tb._enable_vars = {t["id"]: FakeVar(False) for t in TOOLS}
    tb.info_var = FakeVar("")
    tb.star_info_var = FakeVar("")
    tb.window = FakeWindow()
    tb._preview_job = None
    tb._busy = False
    tb._generation = 0
    tb._preview_dirty = False
    return tb


rng = np.random.default_rng(31)
img = np.clip(0.1 + rng.normal(0, 0.01, (128, 128)), 0, None).astype(np.float32)

print("=== 1. _active_state: try/finally + lauter KeyError ===")
tb = make_toolbox()
tb.working = img
tb.enabled["gradient"] = True
tb.param_vars["gradient"]["scale"].set("kaputt")
state = tb._snapshot_params()
try:
    tb._run_pipeline(img, state)
    check("Exception ausgeloest", False)
except ValueError:
    check("Exception ausgeloest", True)
check("_active_state nach Fehler auf None aufgeraeumt",
      getattr(tb, "_active_state", "x") is None,
      f"({getattr(tb, '_active_state', 'x')!r})")
tb.param_vars["gradient"]["scale"].set(50)
check("_p liest nach Fehler wieder live", tb._p("gradient", "scale") == 50)

# Fehlender Key im Snapshot -> KeyError statt stillem Tk-Zugriff
tb2 = make_toolbox()
tb2.working = img
state2 = tb2._snapshot_params()
del state2["params"]["gradient"]["scale"]
tb2._active_state = state2
try:
    tb2._p("gradient", "scale")
    check("Fehlender Snapshot-Key -> KeyError", False)
except KeyError:
    check("Fehlender Snapshot-Key -> KeyError", True)
finally:
    tb2._active_state = None

print("=== 2. WCS beim Speichern: allow_wcs ===")
from astropy.wcs import WCS
from astropy.io import fits

w = WCS(naxis=2)
w.wcs.crval = [150.0, 2.0]
w.wcs.crpix = [64.0, 64.0]
w.wcs.cdelt = [-0.0002, 0.0002]
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]


class FakeSol:
    success = True
    wcs = w


tb3 = make_toolbox()
tb3.wcs_solution = FakeSol()
_TMP = __import__('pathlib').Path(__import__('tempfile').mkdtemp(prefix='pn_rf_'))
p1 = str(_TMP / '_rf_with_wcs.fits')
p2 = str(_TMP / '_rf_without_wcs.fits')
ok1 = tb3._save_array(img, p1, allow_wcs=True)
flag1 = tb3._last_save_wcs_written  # sofort lesen (2. Aufruf setzt zurueck)
ok2 = tb3._save_array(img, p2, allow_wcs=False)
flag2 = tb3._last_save_wcs_written
h1 = fits.getheader(p1)
h2 = fits.getheader(p2)
check("allow_wcs=True: WCS geschrieben",
      ok1 and "CRPIX1" in h1 and flag1 is True)
check("allow_wcs=False: kein WCS, Flag False",
      ok2 and "CRPIX1" not in h2 and flag2 is False)
os.remove(p1)
os.remove(p2)

print("=== 3. resize_image: (H,W,1) behaelt Kanalachse ===")
hcw = rng.random((40, 50, 1)).astype(np.float32)
out_hcw = AstroTools.resize_image(hcw, 50, 'lanczos')
check("(H,W,1) -> (H/2,W/2,1)", out_hcw.shape == (20, 25, 1),
      f"({out_hcw.shape})")
out_hcw2 = AstroTools.resize_image(hcw, 200, 'bicubic')
check("(H,W,1) Upscale -> Kanalachse", out_hcw2.shape == (80, 100, 1),
      f"({out_hcw2.shape})")

print("=== 4. brightness_mask: lo > hi wird getauscht ===")
grad = np.linspace(0, 1, 256, dtype=np.float32)[None, :].repeat(32, axis=0)
m_swap = AstroTools.brightness_mask(grad, lo=0.8, hi=0.2)
m_norm = AstroTools.brightness_mask(grad, lo=0.2, hi=0.8)
check("lo>hi == getauschtes lo/hi", np.allclose(m_swap, m_norm, atol=1e-6))
check("weiterhin weicher Ramp (nicht hart)",
      0.0 < float(m_swap[0, 128]) < 1.0, f"({float(m_swap[0, 128]):.3f})")

print("=== 5. star_mask: NaN-Koordinaten ===")
stars_nan = {"x": np.array([10.0, np.nan, 30.0]),
             "y": np.array([10.0, 20.0, np.inf])}
try:
    m_nan = AstroTools.star_mask(img, stars=stars_nan, radius=5.0)
    check("NaN/inf gefiltert, kein Absturz",
          m_nan.shape == img.shape and float(m_nan[10, 10]) > 0.5
          and float(m_nan[0, 0]) < 1e-4  # nur Gauß-Auslaeufer, kein Blob
          and float(m_nan[20, 30]) < 1e-4)
except Exception as e:
    check("NaN/inf gefiltert, kein Absturz", False, f"({e})")

print("=== 6. _set_image: p99.9~0 eskaliert nicht ===")
tb4 = make_toolbox()
msgs = []
tb4.status_callback = lambda m: msgs.append(m)
spiky = np.zeros((64, 64), dtype=np.float32)
spiky[10, 10] = 100.0  # ein Ausreisser, Rest 0 -> p99.9 = 0
tb4._set_image(spiky, "Spiky")
check("Kein 1e6-Escalation (Max <= 1)",
      float(tb4.working.max()) <= 1.0, f"(max={float(tb4.working.max()):.3f})")
check("Statusmeldung 'nicht skalierbar'",
      any("nicht skalierbar" in m for m in msgs), f"({msgs})")
check("Generation erhoeht", tb4._generation == 1)

# Normalfall weiterhin skalierend
tb5 = make_toolbox()
msgs5 = []
tb5.status_callback = lambda m: msgs5.append(m)
normal = np.full((64, 64), 50.0, dtype=np.float32)
tb5._set_image(normal, "Normal")
check("Normalfall: auf ~1 skaliert",
      abs(float(tb5.working.max()) - 1.0) < 0.05,
      f"(max={float(tb5.working.max()):.3f})")

print("=== 7. Leere Ebenenliste wird respektiert ===")
tb6 = make_toolbox()
tb6.working = img
tb6.layers = []
tb6.enabled["colorize"] = True
out_empty = tb6._run_pipeline(img)
check("Leere Layer-Liste: Pipeline = Identitaet",
      np.allclose(out_empty, img, atol=1e-6))
snap = tb6._snapshot_params()
check("Snapshot: layers == []", snap["layers"] == [],
      f"({snap['layers']})")

print("=== 8. Generationszaehler: veraltete Bake-Ergebnisse ===")
tb7 = make_toolbox()
tb7.working = img.copy()
tb7.original = img.copy()
tb7.preview_source = img.copy()
tb7.layers = list(PIPELINE_ORDER)
msgs7 = []
tb7.status_callback = lambda m: msgs7.append(m)
tb7._generation = 5
tb7._busy = True
new_result = np.full((64, 64), 0.5, dtype=np.float32)
tb7._finish_bake(new_result, gen=3)  # veraltet
check("Veraltetes Bake verworfen (working unveraendert)",
      np.allclose(tb7.working, img, atol=1e-6))
check("Verworfen-Meldung", any("verworfen" in m for m in msgs7),
      f"({msgs7})")
check("_busy aufgeraeumt", tb7._busy is False)
check("Generation unveraendert", tb7._generation == 5)

tb7._busy = True
tb7._finish_bake(new_result, gen=5)  # aktuell
check("Aktuelles Bake angewendet",
      np.allclose(tb7.working, new_result, atol=1e-6))
check("Generation nach Bake erhoeht", tb7._generation == 6)

print("=== 9. _px_scale ===")
tb8 = make_toolbox()
tb8.working = np.zeros((2048, 2048), dtype=np.float32)
small = np.zeros((512, 512), dtype=np.float32)
check("_px_scale 512/2048 = 0.25",
      abs(tb8._px_scale(small) - 0.25) < 1e-9,
      f"({tb8._px_scale(small)})")
tb8.working = None
check("_px_scale ohne working = 1.0", tb8._px_scale(small) == 1.0)

print("=== 10. _finish_preview: veraltete Generation ===")
tb9 = make_toolbox()
tb9._generation = 5
tb9._busy = True
tb9._preview_dirty = False
# wuerde _display_array aufrufen -> headless Crash (kein preview_frame);
# bei korrektem Verwerfen passiert nichts
try:
    tb9._finish_preview(img, gen=3)
    check("Veraltete Preview verworfen (kein Display)", True)
except Exception as e:
    check("Veraltete Preview verworfen (kein Display)", False, f"({e})")
check("_busy aufgeraeumt", tb9._busy is False)

print("=== 11. Busy-Guards ===")
tb10 = make_toolbox()
tb10.working = img.copy()
tb10.original = img.copy()
tb10.preview_source = img.copy()
msgs10 = []
tb10.status_callback = lambda m: msgs10.append(m)
tb10.result_getter = lambda: np.full((32, 32), 0.7, dtype=np.float32)
tb10._busy = True
tb10._load_result()
check("_load_result bei _busy: Frühreturn",
      np.allclose(tb10.working, img, atol=1e-6)
      and any("Bitte warten" in m for m in msgs10))
tb10._reset()
check("_reset bei _busy: Frühreturn",
      np.allclose(tb10.working, img, atol=1e-6))
tb10._busy = False
tb10._load_result()
check("_load_result ohne _busy: laedt",
      tb10.working.shape == (32, 32))

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE REVIEW-FIX-TESTS BESTANDEN")
