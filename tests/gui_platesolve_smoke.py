"""GUI-Test: Plate-Solve-Dialog, Solve-Ablauf und WCS-FITS-Export."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import customtkinter as ctk

ctk.set_appearance_mode("dark")
root = ctk.CTk()
root.withdraw()

from gui.astro_toolbox import AstroToolboxWindow
from gui.platesolve_dialog import PlateSolveDialog, parse_ra, parse_dec, current_epoch
from core.catalog import GaiaCatalog
from core.platesolver import SolveResult, tangent_plane
from astropy.wcs import WCS
from astropy.io import fits

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


TMP = Path(tempfile.mkdtemp(prefix="pn_psgui_"))

print("=== 1. Parse-Helfer ===")
check("parse_ra Dezimal", abs(parse_ra("56.75") - 56.75) < 1e-9)
check("parse_ra h:m:s", abs(parse_ra("3:47:00") - 56.75) < 1e-9,
      f"({parse_ra('3:47:00')})")
check("parse_ra 3h47m12s", abs(parse_ra("3h47m12s") - 56.80) < 1e-6,
      f"({parse_ra('3h47m12s')})")
check("parse_dec Dezimal negativ", abs(parse_dec("-24.12") + 24.12) < 1e-9)
check("parse_dec +24:07:12", abs(parse_dec("+24:07:12") - 24.12) < 1e-6,
      f"({parse_dec('+24:07:12')})")
check("parse_dec 24d07m12s", abs(parse_dec("24d07m12s") - 24.12) < 1e-6)
check("current_epoch plausibel", 2020.0 < current_epoch() < 2100.0,
      f"({current_epoch():.2f})")

print("=== 2. Synthetisches Bild + Katalog ===")
W, H = 400, 300
RA_C, DEC_C = 100.0, -20.0
SCALE = 3.0  # arcsec/px
rng = np.random.default_rng(42)

# Katalog: Sternfeld um (RA_C, DEC_C)
N = 1500
ra_f = RA_C + rng.uniform(-0.35, 0.35, N) / math.cos(math.radians(DEC_C))
dec_f = DEC_C + rng.uniform(-0.35, 0.35, N)
mag_f = rng.uniform(10, 17, N).astype(np.float32)
cat_path = str(TMP / "gui_cat.npz")
GaiaCatalog.save(cat_path, ra_f, dec_f, mag_f, bin_size_deg=0.5)

# Wahres WCS + Bild
truth = WCS(naxis=2)
truth.wcs.crpix = [W / 2.0 + 0.5, H / 2.0 + 0.5]
truth.wcs.crval = [RA_C, DEC_C]
truth.wcs.cdelt = [-SCALE / 3600.0, -SCALE / 3600.0]
truth.wcs.ctype = ["RA---TAN", "DEC--TAN"]
px, py = truth.world_to_pixel_values(ra_f, dec_f)
img = np.full((H, W), 0.05, dtype=np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
amp = np.clip(0.5 * np.power(10.0, -0.4 * (mag_f - 12.0)), 0.02, 0.95)
for x, y, a in zip(px, py, amp):
    if not (8 <= x < W - 8 and 8 <= y < H - 8):
        continue
    img += (a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
img += rng.normal(0, 0.008, (H, W)).astype(np.float32)
img = np.clip(img, 0, None).astype(np.float32)

print("=== 3. Toolbox + Dialog oeffnen ===")
tb = AstroToolboxWindow(root)
tb._set_image(img, "Testbild")
pump(0.5)
tb._open_platesolve()
pump(0.8)
check("Dialog geoeffnet", getattr(tb, "_ps_dialog", None) is not None)
dlg = tb._ps_dialog
check("Dialog-Typ", isinstance(dlg, PlateSolveDialog))
check("Bild-Info gesetzt", f"{W}x{H}" in dlg.image_info_var.get(),
      f"({dlg.image_info_var.get()})")

# Builder ein-/ausblenden
dlg._toggle_builder()
pump(0.2)
check("Builder sichtbar", dlg.builder_visible.get() is True)
dlg._toggle_builder()
pump(0.2)
check("Builder wieder verborgen", dlg.builder_visible.get() is False)

print("=== 4. Katalog laden ===")
dlg.catalog_path_var.set(cat_path)
dlg._on_load_catalog()
pump(0.3)
check("Katalog geladen", dlg.catalog is not None and len(dlg.catalog) == N,
      f"({len(dlg.catalog) if dlg.catalog else 0})")
check("Katalog-Info aktualisiert", "Sterne" in dlg.catalog_info_var.get(),
      f"({dlg.catalog_info_var.get()[:50]})")
check("Pfad in Toolbox gemerkt", tb._gaia_catalog_path == cat_path)

print("=== 5. Loesen ===")
dlg.ra_var.set(f"{RA_C + 0.01:.6f}")
dlg.dec_var.set(f"{DEC_C - 0.008:.6f}")
dlg.scale_var.set(f"{SCALE * 1.04:.4f}")
dlg.rot_var.set("2.0")
dlg.epoch_var.set("2025.90")
dlg.search_var.set("100")
dlg._on_solve()
pump(6.0)
check("Solve abgeschlossen", dlg._pending_result is not None)
res = dlg._pending_result
if res is not None:
    check("Solve erfolgreich", res.success, f"({res.message})")
    if res.success:
        d_ra = abs(res.center_ra - RA_C) * math.cos(math.radians(DEC_C)) * 3600
        d_dec = abs(res.center_dec - DEC_C) * 3600
        check("Zentrum genau (<20\")", max(d_ra, d_dec) < 20.0,
              f"(dRA={d_ra:.2f}\", dDec={d_dec:.2f}\")")
        check("Ergebnis-Text gefuellt", "Zentrum" in dlg.result_box.get("1.0", "end"))
        check("WCS-Button aktiviert", str(dlg.wcs_button.cget("state")) == "normal")

print("=== 6. WCS uebernehmen + FITS-Export ===")
dlg._on_take_wcs()
pump(0.3)
check("WCS in Toolbox uebernommen",
      tb.wcs_solution is not None and tb.wcs_solution.success)

fits_path = str(TMP / "solved.fits")
ok = tb._save_array(tb.working, fits_path)
check("FITS gespeichert", ok and Path(fits_path).exists())
with fits.open(fits_path) as hdul:
    hdr = hdul[0].header
check("WCS-Keys im Header", "CTYPE1" in hdr and "CRVAL1" in hdr and "CRPIX1" in hdr,
      f"(CTYPE1={hdr.get('CTYPE1', '?')})")
w_hdr = WCS(hdr)
c_world = w_hdr.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0)
d_ra = abs(c_world.ra.deg - RA_C) * math.cos(math.radians(DEC_C)) * 3600
d_dec = abs(c_world.dec.deg - DEC_C) * 3600
check("Header-WCS Zentrum korrekt (<20\")", max(d_ra, d_dec) < 20.0,
      f"(dRA={d_ra:.2f}\", dDec={d_dec:.2f}\")")

print("=== 7. RGB-FITS-Export mit WCS ===")
rgb = np.stack([tb.working, tb.working * 0.9, tb.working * 0.8], axis=2).astype(np.float32)
rgb_path = str(TMP / "solved_rgb.fits")
ok = tb._save_array(rgb, rgb_path)
check("RGB-FITS gespeichert", ok and Path(rgb_path).exists())
with fits.open(rgb_path) as hdul:
    hdr = hdul[0].header
    check("RGB-FITS hat WCS", "CTYPE1" in hdr)
    check("RGB-FITS 3D", hdul[0].data.ndim == 3)

print("=== 8. Neue Bildgeometrie invalidiert WCS ===")
tb._set_image(img * 0.5, "Neues Bild")
pump(0.3)
check("WCS nach neuem Bild geloescht", tb.wcs_solution is None)

print("=== 9. Aufraeumen ===")
dlg._on_close()
pump(0.3)
check("Dialog geschlossen", getattr(tb, "_ps_dialog", None) is None)
tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-PLATESOLVE-TEST BESTANDEN")
print(f"Temp: {TMP}")
