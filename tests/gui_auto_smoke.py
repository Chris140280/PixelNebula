"""GUI-Test: Automatikmodus und HDR-Werkzeug in der echten Toolbox."""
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


rng = np.random.default_rng(17)
H = W = 256
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# Bild mit Gradient + Rauschen + Kern + Halo + Sternen (Auto sollte viel aktivieren)
img = (0.05 + 0.20 * (xx / W)
       + 0.7 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 14.0 ** 2))
       + 0.06 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 60.0 ** 2)))
for _ in range(12):
    x = rng.uniform(20, W - 20)
    y = rng.uniform(20, H - 20)
    img += 0.5 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.6 ** 2))
img = np.clip(img + rng.normal(0, 0.015, (H, W)), 0, None).astype(np.float32)

tb = AstroToolboxWindow(root)
tb._set_image(img, "Testbild")
pump(0.5)

print("=== 1. Werkzeugliste ===")
check("Werkzeuge vollstaendig", len(tb._tool_buttons) == len(TOOLS) >= 18,
      f"({len(tb._tool_buttons)})")
check("HDR in Pipeline", "hdr" in PIPELINE_ORDER)

print("=== 2. Automatikmodus ===")
status_msgs = []
tb.status_callback = lambda m: status_msgs.append(m)
tb._auto_process()
pump(3.0)
check("Auto: Stretch aktiv", tb.enabled["stretch_ht"] is True)
check("Auto: Gradient aktiv", tb.enabled["gradient"] is True)
check("Auto: Denoise aktiv", tb.enabled["denoise"] is True)
check("Auto: HDR aktiv", tb.enabled["hdr"] is True)
check("Auto: Statusmeldung", any("Automatik" in m for m in status_msgs),
      f"({status_msgs[-1][:80] if status_msgs else 'keine'})")
check("Auto: kein Vorschau-Threadingfehler",
      not any("Vorschau-Fehler" in m or "main thread" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'Fehler' in m]})")
check("Auto: Vorschau gerendert", tb._preview_photo is not None)
check("Auto: Augen-Checkboxen gesetzt",
      tb._enable_vars["stretch_ht"].get() is True
      and tb._enable_vars["hdr"].get() is True)

# Pipeline-Ergebnis plausibel
out = tb._run_pipeline(tb.preview_source)
check("Auto: Pipeline hellt auf",
      float(np.median(out)) > float(np.median(tb.preview_source)),
      f"({float(np.median(tb.preview_source)):.3f} -> {float(np.median(out)):.3f})")

print("=== 3. HDR-Werkzeug manuell ===")
# Erst alles deaktivieren
for tid in list(tb.enabled.keys()):
    tb.enabled[tid] = False
    tb._enable_vars[tid].set(False)
tb._select_tool("hdr")
pump(0.3)
check("HDR-Panel geoeffnet", tb.param_title_var.get() == "HDR (Dynamikkompression)",
      f"({tb.param_title_var.get()})")
tb._enable_vars["hdr"].set(True)
tb._on_tool_toggled("hdr")
tb.param_vars["hdr"]["strength"].set(0.8)
tb.param_vars["hdr"]["scale"].set(16)
tb._schedule_preview()
pump(3.0)
check("HDR: Vorschau gerendert", tb._preview_photo is not None)
out_hdr = tb._run_pipeline(tb.preview_source)
src = tb.preview_source
core_in = float(src[128, 128]) if src.shape[0] > 128 else float(src.max())
check("HDR: Ergebnis unterscheidet sich", not np.allclose(out_hdr, src, atol=1e-4))
check("HDR: Kern reduziert",
      float(out_hdr[128, 128]) < float(src[128, 128]) * 0.9,
      f"({float(src[128, 128]):.3f} -> {float(out_hdr[128, 128]):.3f})")
check("HDR: Deckkraft-Label aktualisiert",
      tb._opacity_labels["hdr"].cget("text") == "100%")

print("=== 4. Automatik setzt sichtbar zurueck ===")
tb._auto_process()
pump(2.0)
check("Auto: nur Auto-Kette aktiv (HDR manuell ueberschrieben)",
      tb.enabled["hdr"] is True and tb.enabled["unsharp"] is False
      and tb.enabled["curves"] is False)

print("=== 5. Aufraeumen ===")
tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-AUTO/HDR-TEST BESTANDEN")
