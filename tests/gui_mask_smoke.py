"""GUI-Test: Resize-Werkzeug, Masken-Dialog und maskenbasierte Farbwerkzeuge
in der echten Toolbox (CustomTkinter)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import time
import numpy as np
import customtkinter as ctk

ctk.set_appearance_mode("dark")
root = ctk.CTk()
root.withdraw()

from gui.astro_toolbox import AstroToolboxWindow, TOOLS, PIPELINE_ORDER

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


class FakeEvent:
    def __init__(self, x, y):
        self.x = x
        self.y = y


rng = np.random.default_rng(23)
H = W = 256
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
nebula = 0.15 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 40.0 ** 2))
img = 0.05 + nebula
for sx, sy in [(60, 200), (200, 60), (90, 90), (210, 210), (40, 40), (220, 130)]:
    img = img + 0.8 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.5 ** 2))
img = np.clip(img + rng.normal(0, 0.004, (H, W)), 0, None).astype(np.float32)

status_msgs = []
tb = AstroToolboxWindow(root)
tb.status_callback = lambda m: status_msgs.append(m)
tb._set_image(img, "Testbild")
pump(0.5)

print("=== 1. Resize-Werkzeug ===")
check("Werkzeuge vollstaendig", len(tb._tool_buttons) == len(TOOLS) >= 18,
      f"({len(tb._tool_buttons)})")
check("Resize letztes Pipeline-Element", PIPELINE_ORDER[-1] == "resize")
tb._select_tool("resize")
pump(0.3)
check("Resize-Panel geoeffnet",
      tb.param_title_var.get() == "Größe ändern (Resize)",
      f"({tb.param_title_var.get()})")
tb._enable_vars["resize"].set(True)
tb._on_tool_toggled("resize")
tb.param_vars["resize"]["percent"].set(50)
tb._schedule_preview()
pump(3.0)
check("Resize: Vorschau gerendert", tb._preview_photo is not None)
check("Resize: kein Vorschau-Fehler",
      not any("Vorschau-Fehler" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'Fehler' in m]})")
out = tb._run_pipeline(tb.preview_source)
check("Resize: Pipeline halbiert",
      out.shape == (tb.preview_source.shape[0] // 2,
                    tb.preview_source.shape[1] // 2),
      f"({out.shape})")
tb.param_vars["resize"]["percent"].set(100)
tb._enable_vars["resize"].set(False)
tb._on_tool_toggled("resize")

print("=== 2. Masken-Dialog ===")
tb._open_mask_dialog()
pump(0.8)
dlg = tb._mask_dialog
check("Dialog geoeffnet", dlg is not None)
check("Sterne-Maske berechnet", dlg is not None and float(dlg.mask.max()) > 0.5,
      f"(max={float(dlg.mask.max()) if dlg else 0:.2f})")
check("Overlay-Foto erzeugt", dlg is not None and dlg._photo is not None)

dlg.source_var.set("Helligkeit")
dlg._on_source("Helligkeit")
pump(0.3)
check("Helligkeit-Maske berechnet",
      0.0 < float(dlg.mask.mean()) < 1.0,
      f"(mean={float(dlg.mask.mean()):.3f})")
dlg.bright_lo_var.set(0.3)
dlg.bright_hi_var.set(0.5)
dlg._recompute_mask()
pump(0.2)

dlg.source_var.set("Manuell")
dlg._on_source("Manuell")
pump(0.3)
dlg.mode_var.set("Rechteck")
dlg.soft_var.set(0.0)  # harte Kanten fuer exakte Assertions
dlg._on_down(FakeEvent(100, 100))
dlg._on_drag(FakeEvent(160, 160))
dlg._on_up(FakeEvent(160, 160))
pump(0.3)
check("Rechteck gezeichnet",
      float(dlg.manual[128, 128]) > 0.5 and float(dlg.manual[10, 10]) == 0.0)
dlg._accept()
pump(0.5)
check("Dialog geschlossen", tb._mask_dialog is None)
check("user_mask uebernommen",
      tb.user_mask is not None and float(tb.user_mask.max()) > 0.5)
check("mask_config aktualisiert",
      abs(tb.mask_config["bright_lo"] - 0.3) < 1e-6,
      f"(bright_lo={tb.mask_config['bright_lo']})")

print("=== 3. Maskenbasiertes Farbwerkzeug ===")
for tid in list(tb.enabled.keys()):
    tb.enabled[tid] = False
    tb._enable_vars[tid].set(False)
tb._select_tool("colorize")
pump(0.3)
check("Masken-Parameter im Panel", "use_mask" in tb.param_vars["colorize"])
tb._enable_vars["colorize"].set(True)
tb._on_tool_toggled("colorize")
pv = tb.param_vars["colorize"]
pv["color"].set("Ha-Rot")
pv["use_mask"].set(True)
pv["mask_source"].set("Manuell")
tb._schedule_preview()
pump(3.0)
check("Kein Vorschau-Fehler (Maske)",
      not any("Vorschau-Fehler" in m or "main thread" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'Fehler' in m or 'thread' in m]})")

src = tb.preview_source
out = tb._run_pipeline(src)
inside = tb.user_mask > 0.5
check("Manuell: innerhalb eingefärbt",
      float(out[..., 1][inside].mean()) < float(src[inside].mean()) * 0.7,
      f"({float(src[inside].mean()):.3f} -> {float(out[..., 1][inside].mean()):.3f})")
check("Manuell: ausserhalb unveraendert",
      np.allclose(out[..., 1][~inside], src[~inside], atol=0.02))

pv["mask_invert"].set(True)
out2 = tb._run_pipeline(src)
check("Invertiert: innerhalb unveraendert",
      np.allclose(out2[..., 1][inside], src[inside], atol=0.02))
check("Invertiert: ausserhalb eingefärbt",
      float(out2[..., 1][~inside].mean()) < float(src[~inside].mean()) * 0.7)
pv["mask_invert"].set(False)

pv["mask_source"].set("Sterne")
tb.mask_config["star_radius"] = 6.0
tb.mask_config["star_softness"] = 1.5
out3 = tb._run_pipeline(src)
check("Sterne: Ecke unveraendert",
      np.allclose(out3[0:15, 0:15, 1], src[0:15, 0:15], atol=0.02))
check("Sterne: Stern eingefärbt",
      float(out3[200, 60, 1]) < float(src[200, 60]) * 0.5,
      f"({float(src[200, 60]):.3f} -> {float(out3[200, 60, 1]):.3f})")

print("=== 4. Bake mit Resize ===")
for tid in list(tb.enabled.keys()):
    tb.enabled[tid] = False
    tb._enable_vars[tid].set(False)
tb.enabled["resize"] = True
tb._enable_vars["resize"].set(True)
tb.param_vars["resize"]["percent"].set(50)
pump(0.5)
tb._apply_bake()
pump(5.0)
check("Bake: working halbiert", tb.working.shape == (128, 128),
      f"({tb.working.shape})")
check("Bake: Info aktualisiert", "128x128" in tb.info_var.get(),
      f"({tb.info_var.get()})")
check("Bake: user_mask invalidiert", tb.user_mask is None)
check("Bake: kein Fehler",
      not any("Fehler" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'Fehler' in m]})")

print("=== 5. Aufraeumen ===")
tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-MASK/RESIZE-TEST BESTANDEN")
