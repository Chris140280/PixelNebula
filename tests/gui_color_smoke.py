"""GUI-Check: neue Farb-/Filter-Werkzeuge in der echten Toolbox."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import customtkinter as ctk

ctk.set_appearance_mode("dark")
root = ctk.CTk()
root.withdraw()

from gui.astro_toolbox import AstroToolboxWindow, TOOLS

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


rng = np.random.default_rng(3)
H = W = 240
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = (0.05 + 0.3 * np.exp(-((xx - W/2)**2 + (yy - H/2)**2) / (2*40.0**2))
       + rng.normal(0, 0.01, (H, W))).astype(np.float32)
img = np.clip(img, 0, None)

import time


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


tb = AstroToolboxWindow(root)
tb._set_image(img, "Testbild")
root.update()

ids = [t["id"] for t in TOOLS]
for tid in ("astro_filter", "channel_mixer", "colorize"):
    check(f"Werkzeug '{tid}' in Liste", tid in ids and tid in tb._tool_buttons)

# astro_filter waehlen + aktivieren + Hubble-Palette
tb._select_tool("astro_filter")
root.update()
check("Parameter-Panel geoefnet", tb.param_title_var.get() == "Astro-Filter / Schmalband")
tb._enable_vars["astro_filter"].set(True)
tb._on_tool_toggled("astro_filter")
tb.param_vars["astro_filter"]["filter"].set("Hubble-Palette (SHO)")
tb.param_vars["astro_filter"]["strength"].set(1.0)
tb._schedule_preview()
pump(2.5)

out = tb._run_pipeline(tb.preview_source)
check("astro_filter Vorschau-Pipeline: RGB aus Mono",
      out.ndim == 3 and out.shape[2] == 3)
check("astro_filter: Hubble erzeugt Farbverlauf",
      float(out[..., 0].std()) > 0.01 or float(out[..., 2].std()) > 0.01)

# channel_mixer
tb._select_tool("channel_mixer")
root.update()
check("Mixer-Panel geoefnet", tb.param_title_var.get() == "Kanal-Mixer (RGB)")
tb._enable_vars["astro_filter"].set(False)
tb.enabled["astro_filter"] = False
tb._enable_vars["channel_mixer"].set(True)
tb._on_tool_toggled("channel_mixer")
out = tb._run_pipeline(tb.preview_source)
check("channel_mixer: Default = Identitaet auf RGB",
      out.ndim == 3 and np.allclose(out, tb.preview_source if tb.preview_source.ndim == 3
                                     else np.stack([tb.preview_source]*3, axis=2), atol=1e-5))

# colorize
tb._select_tool("colorize")
root.update()
check("Colorize-Panel geoefnet", tb.param_title_var.get() == "Einfärben (Farbe)")
tb._enable_vars["channel_mixer"].set(False)
tb.enabled["channel_mixer"] = False
tb._enable_vars["colorize"].set(True)
tb._on_tool_toggled("colorize")
tb.param_vars["colorize"]["color"].set("OIII-Türkis")
tb.param_vars["colorize"]["strength"].set(1.0)
out = tb._run_pipeline(tb.preview_source)
check("colorize: OIII-Türkis -> Gruen > Rot",
      out.ndim == 3 and float(out[..., 1].mean()) > float(out[..., 0].mean()))

# Live-Vorschau rendert mit aktivem colorize
tb._schedule_preview()
pump(2.5)
check("Live-Vorschau mit colorize gerendert", tb._preview_photo is not None)

tb._on_close()
root.update()
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-FARBTEST BESTANDEN")
