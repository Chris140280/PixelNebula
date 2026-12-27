"""
GUI-Smoke-Test: Fahrt die neue CustomTkinter-Oberflaeche real durch.
Seitenwechsel, Settings-Sync, Toolbox oeffnen, Live-Vorschau, Stern-Analyse.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import time
import tkinter as tk
import numpy as np
import customtkinter as ctk

ctk.set_appearance_mode("dark")

from gui.main_window import MainWindow

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


def pump(root, seconds=0.3):
    """Event-Loop fuer eine gewisse Zeit laufen lassen"""
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


print("=== 1. Hauptfenster starten ===")
root = ctk.CTk()
app = MainWindow(root)
pump(root, 1.0)
check("Hauptfenster konstruiert", True)

print("=== 2. Seitenwechsel ===")
for key, label in MainWindow.PAGES:
    try:
        app._show_page(key)
        pump(root, 0.15)
        check(f"Seite '{label}'", app._active_page == key)
    except Exception as e:
        check(f"Seite '{label}'", False, str(e))

print("=== 3. Dateiliste & Info ===")
app._show_page("light")
app.light_files.append("C:/fake/frame1.tiff")
app.light_listbox.insert(tk.END, "frame1.tiff")
app._update_file_info()
check("Light-Info aktualisiert", app.light_info_var.get() == "1 Light Frames",
      f"({app.light_info_var.get()})")

print("=== 4. Settings-Sync ===")
app.stack_method_var.set("median")
app.align_method_var.set("stars")
app._sync_ui_to_project()
s = app.current_project.settings
check("Sync stack_method", s.stack_method == "median")
check("Sync align_method", s.align_method == "stars")
check("Sync bg_defaults", s.stack_background_subtract is True and abs(s.stack_white_percentile - 99.9) < 1e-6)

print("=== 5. Toolbox oeffnen (mit synthetischem Ergebnis) ===")
rng = np.random.default_rng(5)
H = W = 300
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = 0.05 + 0.1 * (xx / W) + rng.normal(0, 0.005, (H, W)).astype(np.float32)
for _ in range(30):
    x, y = rng.uniform(10, W - 10), rng.uniform(10, H - 10)
    f = rng.uniform(0.3, 1.2)
    ix, iy = int(x), int(y)
    gy, gx = np.mgrid[iy - 4:iy + 5, ix - 4:ix + 5]
    img[iy - 4:iy + 5, ix - 4:ix + 5] += f * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 1.5 ** 2))
img = np.clip(img, 0, 1).astype(np.float32)


class FakeProcessor:
    result = img


app.last_processor = FakeProcessor()
app._open_toolbox()
pump(root, 1.5)
check("Toolbox geoeffnet", hasattr(app, "_toolbox") and app._toolbox is not None)
tb = app._toolbox
check("Toolbox hat Bild geladen", tb.original is not None and tb.original.shape == (H, W))
check("Info-Text gesetzt", "300x300" in tb.info_var.get(), f"({tb.info_var.get()})")

print("=== 6. Werkzeug waehlen & Live-Vorschau ===")
tb._select_tool("stretch_asinh")
pump(root, 0.3)
check("Parameter-Panel aufgebaut", tb.param_title_var.get() == "Stretch (Arcsinh)",
      f"({tb.param_title_var.get()})")

tb._enable_vars["stretch_asinh"].set(True)
tb.enabled["stretch_asinh"] = True
tb.param_vars["stretch_asinh"]["factor"].set(25.0)
tb._schedule_preview()
pump(root, 2.5)
check("Live-Vorschau gerendert", tb._preview_photo is not None)

print("=== 7. Stern-Analyse ===")
tb._analyze_stars()
pump(root, 3.0)
star_text = tb.star_info_var.get()
check("Stern-Analyse liefert Ergebnis", "Sterne" in star_text and "FWHM" in star_text,
      f"({star_text.replace(chr(10), ' | ')})")

print("=== 8. Weitere Werkzeuge durchschalten ===")
for tid in ("gradient", "denoise", "unsharp", "clahe", "curves", "stretch_ht"):
    try:
        tb._select_tool(tid)
        tb._enable_vars[tid].set(True)
        tb.enabled[tid] = True
        pump(root, 0.2)
        check(f"Werkzeug '{tid}' aktivierbar", True)
    except Exception as e:
        check(f"Werkzeug '{tid}' aktivierbar", False, str(e))
tb._schedule_preview()
pump(root, 3.0)
check("Kombinierte Vorschau gerendert", tb._preview_photo is not None)

print("=== 9. Zuruecksetzen ===")
tb._reset()
pump(root, 1.0)
check("Reset: keine Werkzeuge mehr aktiv", not any(tb.enabled.values()))
check("Reset: Working == Original", tb.working is not None and np.allclose(tb.working, tb.original))

print("=== 10. Aufraeumen ===")
try:
    tb.window.destroy()
    pump(root, 0.3)
    root.destroy()
    check("Fenster geschlossen", True)
except Exception as e:
    check("Fenster geschlossen", False, str(e))

print()
print("=== Ergebnis ===")
if FAILURES:
    print(f"{len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("GUI-SMOKE-TEST BESTANDEN")
