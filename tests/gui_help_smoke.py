"""GUI-Test: Hilfebereich (Help-Dialog) im Hauptfenster und in der Toolbox."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import time
import numpy as np
import customtkinter as ctk

ctk.set_appearance_mode("dark")

from gui.main_window import MainWindow
from gui.help_dialog import HelpDialog, HELP_TOPICS, find_project_file

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def pump(root, seconds=0.3):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


print("=== 1. Hauptfenster + Hilfe-Button ===")
root = ctk.CTk()
app = MainWindow(root)
pump(root, 1.0)
check("Hauptfenster konstruiert", True)

app._show_help()
pump(root, 0.8)
dlg = getattr(app, "_help_dialog", None)
check("Hilfe-Dialog geoeffnet", dlg is not None)
check("Startthema Schnellstart", dlg is not None and dlg._selected == "schnellstart",
      f"({dlg._selected if dlg else None})")

print("=== 2. Themen durchschalten ===")
topic_keys = [k for k, _, _ in HELP_TOPICS]
check("7 Themen definiert", len(topic_keys) == 7, f"({topic_keys})")
for key in topic_keys:
    dlg._select_topic(key)
    pump(root, 0.15)
    content = dlg.textbox.get("0.0", "end")
    check(f"Thema '{key}': Inhalt geladen",
          dlg._selected == key and len(content) > 200,
          f"({len(content)} Zeichen)")
check("Themen-Buttons vorhanden", len(dlg._topic_buttons) == 7)

print("=== 3. Ueber-Dialog ===")
app._show_about()
pump(root, 0.5)
check("Ueber oeffnet Thema 'ueber'", dlg._selected == "ueber")
ueber_text = dlg.textbox.get("0.0", "end")
from _version import __version__ as EXPECTED_VERSION
check("Ueber enthaelt Version", EXPECTED_VERSION in ueber_text)
check("Ueber enthaelt GPL-Hinweis", "GNU General Public License" in ueber_text)
check("Ueber enthaelt Third-Party-Hinweis", "THIRD_PARTY_LICENSES.md" in ueber_text)

print("=== 4. Wiederöffnen fokussiert statt Duplikat ===")
app._show_help()
pump(root, 0.4)
check("Gleicher Dialog (kein Duplikat)", getattr(app, "_help_dialog", None) is dlg)
check("Thema zurueck auf Schnellstart", dlg._selected == "schnellstart")

print("=== 5. Dateisuche ===")
check("HANDBUCH.md auffindbar", find_project_file("HANDBUCH.md") is not None)
check("THIRD_PARTY_LICENSES.md auffindbar",
      find_project_file("THIRD_PARTY_LICENSES.md") is not None)
check("LICENSE auffindbar", find_project_file("LICENSE") is not None)
check("Nichtvorhandenes -> None", find_project_file("gibts_nicht.xyz") is None)

print("=== 6. Toolbox-Hilfe ===")
from gui.astro_toolbox import AstroToolboxWindow
rng = np.random.default_rng(3)
img = np.clip(0.1 + rng.normal(0, 0.01, (128, 128)), 0, None).astype(np.float32)
tb = AstroToolboxWindow(root)
tb._set_image(img, "Testbild")
pump(root, 0.8)
tb._show_help()
pump(root, 0.8)
tb_dlg = getattr(tb, "_help_dialog", None)
check("Toolbox-Hilfe geoeffnet", tb_dlg is not None)
check("Toolbox startet mit Thema 'werkzeugkasten'",
      tb_dlg is not None and tb_dlg._selected == "werkzeugkasten",
      f"({tb_dlg._selected if tb_dlg else None})")
tb_dlg.window.destroy()
tb._help_dialog = None
tb._on_close()
pump(root, 0.3)

print("=== 7. Aufraeumen ===")
dlg.window.destroy()
app._help_dialog = None
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-HILFE-TEST BESTANDEN")
