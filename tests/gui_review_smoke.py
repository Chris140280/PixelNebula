"""GUI-Regressionstest fuer die Review-Fixes: Polling-Resilience,
Generationszaehler ueber die Queue, Busy-Guards, asynchrone Automatik."""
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


rng = np.random.default_rng(41)
img = np.clip(0.1 + rng.normal(0, 0.01, (256, 256)), 0, None).astype(np.float32)
yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
for sx, sy in [(60, 200), (200, 60), (128, 128)]:
    img += (0.6 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
img = np.clip(img, 0, None).astype(np.float32)

status_msgs = []
tb = AstroToolboxWindow(root)
tb.status_callback = lambda m: status_msgs.append(m)
tb._set_image(img, "Testbild")
pump(1.0)

print("=== 1. Polling ueberlebt fehlerhafte Message ===")
gen0 = tb._generation
tb._result_queue.put(("preview", "kaputt"))  # loest Exception in _display_array aus
pump(0.6)
check("Polling laeuft weiter (after_id gesetzt)", tb._poll_after_id is not None)
check("_busy aufgeraeumt", tb._busy is False)
# gueltige Message danach wird verarbeitet
tb._result_queue.put(("preview", img, gen0))
pump(0.6)
check("Gueltige Preview danach angezeigt", tb._preview_photo is not None)
check("Polling immer noch aktiv", tb._poll_after_id is not None)

print("=== 2. Generationszaehler ueber die Queue (Bake) ===")
img2 = np.clip(img * 0.5, 0, None).astype(np.float32)
tb._set_image(img2, "Zweitbild")   # erhoeht Generation
pump(0.8)
gen1 = tb._generation
check("Generation nach Bildwechsel erhoeht", gen1 == gen0 + 1,
      f"({gen0} -> {gen1})")
bake_result = np.full((64, 64), 0.5, dtype=np.float32)
tb._result_queue.put(("bake", bake_result, gen0))  # veraltete Generation
pump(0.6)
check("Veraltetes Bake verworfen",
      tb.working.shape == (256, 256) and np.allclose(tb.working, img2, atol=1e-5),
      f"(working shape={tb.working.shape})")
check("Verworfen-Meldung", any("verworfen" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'verworfen' in m]})")
tb._result_queue.put(("bake", bake_result, gen1))  # aktuelle Generation
pump(0.8)
check("Aktuelles Bake angewendet", tb.working.shape == (64, 64),
      f"({tb.working.shape})")
check("Generation nach Bake erhoeht", tb._generation == gen1 + 1)

print("=== 3. Busy-Guards ===")
tb._set_image(img, "Drittbild")
pump(0.8)
before = tb.working.copy()
tb.result_getter = lambda: np.full((32, 32), 0.9, dtype=np.float32)
tb._busy = True
tb._load_result()
check("_load_result bei _busy: nichts geladen",
      np.allclose(tb.working, before, atol=1e-6)
      and any("Bitte warten" in m for m in status_msgs))
tb._reset()
check("_reset bei _busy: nichts zurueckgesetzt",
      np.allclose(tb.working, before, atol=1e-6))
tb._busy = False
pump(0.3)

print("=== 4. Asynchrone Automatik ===")
msgs_before = len(status_msgs)
tb._auto_process()
check("Automatik startet asynchron (_busy gesetzt)", tb._busy is True)
pump(4.0)
check("Automatik fertig (_busy aufgeraeumt)", tb._busy is False)
check("Stretch aktiviert", tb.enabled.get("stretch_ht") is True)
check("Statusmeldung enthaelt Automatik",
      any("Automatik" in m for m in status_msgs[msgs_before:]),
      f"({status_msgs[msgs_before:]})")
check("Kein Automatik-Fehler",
      not any("Automatik fehlgeschlagen" in m for m in status_msgs))
out = tb._run_pipeline(tb.preview_source)
check("Pipeline nach Automatik laeuft", np.all(np.isfinite(out)))

print("=== 5. Vorschau nach alledem noch intakt ===")
tb._schedule_preview()
pump(2.5)
check("Preview gerendert", tb._preview_photo is not None)
check("Kein Vorschau-Fehler",
      not any("Vorschau-Fehler" in m for m in status_msgs),
      f"({[m for m in status_msgs if 'Fehler' in m]})")

print("=== 6. Aufraeumen ===")
tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-REVIEW-FIX-TEST BESTANDEN")
