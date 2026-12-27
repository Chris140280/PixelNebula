"""GUI-Test: Ebenen-System in der echten Toolbox (CustomTkinter)."""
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


rng = np.random.default_rng(5)
H = W = 200
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
img = np.clip(0.1 + 0.4 * np.exp(-((xx - W/2)**2 + (yy - H/2)**2) / (2 * 35.0**2))
              + rng.normal(0, 0.01, (H, W)), 0, None).astype(np.float32)

tb = AstroToolboxWindow(root)
tb._set_image(img, "Testbild")
pump(0.5)

print("=== 1. Ebenenliste ===")
check("Ebenen in Liste vollstaendig", len(tb._tool_buttons) == len(TOOLS) >= 18,
      f"({len(tb._tool_buttons)})")
check("Layers == PIPELINE_ORDER", tb.layers == list(PIPELINE_ORDER))
check("Alle Ebenen unsichtbar", not any(tb.enabled.values()))
check("Deckkraft-Labels vorhanden", len(tb._opacity_labels) == len(TOOLS))

print("=== 2. Auswahl & Parameter ===")
tb._select_tool("curves")
pump(0.2)
check("Titel = Kurven", tb.param_title_var.get() == "Kurven",
      f"({tb.param_title_var.get()})")
check("Highlight gesetzt",
      tb._tool_buttons["curves"].cget("fg_color") == "#1f6aa5")

print("=== 3. Sichtbarkeit umschalten ===")
tb._enable_vars["curves"].set(True)
tb._on_tool_toggled("curves")
check("enabled gesetzt", tb.enabled["curves"] is True)
tb.param_vars["curves"]["midtones"].set(0.7)
tb._schedule_preview()
pump(2.5)
check("Vorschau gerendert", tb._preview_photo is not None)
out_visible = tb._run_pipeline(tb.preview_source)

tb._enable_vars["curves"].set(False)
tb._on_tool_toggled("curves")
out_hidden = tb._run_pipeline(tb.preview_source)
check("unsichtbar -> unveraendert",
      np.allclose(out_hidden, tb.preview_source, atol=1e-6))
check("sichtbar -> veraendert",
      not np.allclose(out_visible, tb.preview_source, atol=1e-4))

print("=== 4. Deckkraft ===")
tb._enable_vars["curves"].set(True)
tb._on_tool_toggled("curves")
tb.opacity_vars["curves"].set(1.0)
full = tb._run_pipeline(tb.preview_source)
tb.opacity_vars["curves"].set(0.5)
check("Deckkraft gelesen", abs(tb._layer_opacity("curves") - 0.5) < 1e-6)
half = tb._run_pipeline(tb.preview_source)
check("Deckkraft 0.5 mischt",
      np.allclose(half, 0.5 * tb.preview_source + 0.5 * full, atol=1e-5))

print("=== 5. Reihenfolge aendern ===")
tb._select_tool("curves")
idx0 = tb.layers.index("curves")
tb._move_layer(1)
check("Hoeher: Index +1", tb.layers.index("curves") == idx0 + 1)
tb._move_layer(-1)
check("Tiefer: zurueck", tb.layers.index("curves") == idx0)
for _ in range(len(tb.layers)):
    tb._move_layer(1)
check("Oben angekommen", tb.layers.index("curves") == len(tb.layers) - 1)
tb._move_layer(1)  # ueber das obere Ende hinaus: keine Aenderung
check("Limit oben respektiert",
      tb.layers.index("curves") == len(tb.layers) - 1)

print("=== 6. Entfernen & Wiederhinzufuegen ===")
tb._select_tool("curves")
tb._remove_layer()
check("Ebene entfernt", "curves" not in tb.layers
      and len(tb.layers) == len(TOOLS) - 1)
check("Auswahl geleert", tb.selected_tool is None)
check("Liste neu aufgebaut", "curves" not in tb._tool_buttons)
tb._add_layer_command("Kurven")
check("Ebene wieder hinzugefuegt (oben)", tb.layers[-1] == "curves")
check("Ebene selektiert", tb.selected_tool == "curves")
check("Liste enthaelt curves wieder", "curves" in tb._tool_buttons)

print("=== 7. Reset ===")
tb._reset()
pump(0.5)
check("Reset: Layers Standard", tb.layers == list(PIPELINE_ORDER))
check("Reset: alle unsichtbar", not any(tb.enabled.values()))
check("Reset: Deckkraft 1.0",
      all(abs(tb._layer_opacity(t["id"]) - 1.0) < 1e-6 for t in TOOLS))
check("Reset: Working == Original",
      tb.working is not None and np.allclose(tb.working, tb.original))

tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-EBENENTEST BESTANDEN")
