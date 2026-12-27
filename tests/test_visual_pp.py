"""Tests fuer visuelle Nachbearbeitung: Core-Funktionen + GUI-Fenster"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import tempfile
from pathlib import Path

print('=== Test 1: SCNR (Gruenreduktion) ===')
from core.postprocessing import apply_scnr, adjust_saturation, stretch_histogram_ht, apply_visual, VisualAdjustments

# Bild mit starkem Gruenstich
img = np.zeros((50, 50, 3), dtype=np.float32)
img[:, :, 0] = 0.3
img[:, :, 1] = 0.8  # Gruen dominiert
img[:, :, 2] = 0.3

out = apply_scnr(img, 1.0)
assert out[:, :, 1].max() <= 0.3 + 1e-6, 'SCNR sollte Gruen auf max(R,B) begrenzen'
out_half = apply_scnr(img, 0.5)
assert 0.3 < out_half[:, :, 1].mean() < 0.8, 'Halbe Staerke sollte zwischen liegen'
out_none = apply_scnr(img, 0.0)
assert np.allclose(out_none, img), 'Staerke 0 = unveraendert'
# Graustufen unveraendert
gray = np.zeros((50, 50), dtype=np.float32)
assert np.allclose(apply_scnr(gray, 1.0), gray)
print('OK')

print()
print('=== Test 2: Saettigung ===')
rgb = np.random.default_rng(1).random((30, 30, 3)).astype(np.float32)
gray_out = adjust_saturation(rgb, 0.0)
# Bei Saettigung 0 sollten alle Kanaele gleich sein (Luminanz)
assert np.allclose(gray_out[:, :, 0], gray_out[:, :, 1], atol=1e-5)
assert np.allclose(gray_out[:, :, 1], gray_out[:, :, 2], atol=1e-5)
orig = adjust_saturation(rgb, 1.0)
assert np.allclose(orig, rgb, atol=1e-5)
boosted = adjust_saturation(rgb, 2.0)
assert boosted.std() > rgb.std(), 'Boost sollte Kontrast der Kanaele vergroessern'
print('OK')

print()
print('=== Test 3: HT-Stretch ===')
# Dunkles Bild
dark = np.full((20, 20), 0.1, dtype=np.float32)
dark[5:10, 5:10] = 0.5

# Neutral: Schwarzpunkt 0, Mitteltone 0.5 -> lineare Skalierung
neutral = stretch_histogram_ht(dark, 0.0, 1.0, 0.5)
assert np.allclose(neutral, dark, atol=1e-5)

# Schwarzpunkt anheben -> Hintergrund wird schwarz
stretched = stretch_histogram_ht(dark, 0.1, 1.0, 0.5)
assert stretched[0, 0] < 1e-5, 'Hintergrund auf Schwarzpunkt sollte 0 sein'
assert stretched[7, 7] > 0.4, 'Signal sollte erhalten bleiben'

# Mitteltone verkleinern -> aufhellen
bright = stretch_histogram_ht(dark, 0.0, 1.0, 0.25)
assert bright[0, 0] > dark[0, 0], 'Mitteltone 0.25 sollte aufhellen'

# Weisspunkt senken -> Clipping
clipped = stretch_histogram_ht(dark, 0.0, 0.3, 0.5)
assert clipped.max() <= 1.0 and clipped[7, 7] >= 0.99
print('OK')

print()
print('=== Test 4: apply_visual Pipeline (RGB) ===')
rng = np.random.default_rng(7)
base = rng.normal(0.1, 0.02, (100, 120, 3)).astype(np.float32)
base = np.clip(base, 0, None)
# Sterne
yy, xx = np.mgrid[0:100, 0:120]
for _ in range(10):
    x, y = rng.integers(5, 115), rng.integers(5, 95)
    base += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8.0)[:, :, None].astype(np.float32) * 0.8
base = np.clip(base, 0, 1)

adj = VisualAdjustments(
    stretch_method='histogram', black_point=0.08, midtones=0.3,
    saturation=1.5, scnr=0.5, background_neutralize=True,
)
out1 = apply_visual(base, adj)
out2 = apply_visual(base, adj)
assert np.allclose(out1, out2), 'Pipeline muss deterministisch sein'
assert out1.shape == base.shape
assert out1.min() >= 0 and out1.max() <= 1
# Stretch sollte aufgehellt haben
assert out1.mean() > base.mean()
print(f'Mean vorher/nachher: {base.mean():.4f} / {out1.mean():.4f}')
print('OK')

print()
print('=== Test 5: apply_visual Pipeline (Graustufen) ===')
mono = base[:, :, 0].copy()
adj_mono = VisualAdjustments(stretch_method='arcsinh', stretch_factor=20,
                             saturation=2.0, scnr=1.0)  # Farbe wird ignoriert
out_mono = apply_visual(mono, adj_mono)
assert out_mono.shape == mono.shape
assert out_mono.mean() > mono.mean()
print('OK')

print()
print('=== Test 6: Hintergrund-Extraktion in Pipeline ===')
# Bild mit Gradient
grad = np.linspace(0, 0.3, 120, dtype=np.float32)[None, :].repeat(100, axis=0)
grad = np.stack([grad, grad, grad], axis=2)
adj_bg = VisualAdjustments(stretch_method='none', background_extract=True,
                           background_strength=1.0, background_scale=30)
out_bg = apply_visual(grad, adj_bg)
# Nach Extraktion sollte der Gradient flacher sein
col_means_before = grad.mean(axis=(0, 2))
col_means_after = out_bg.mean(axis=(0, 2))
gradient_before = col_means_before.max() - col_means_before.min()
gradient_after = col_means_after.max() - col_means_after.min()
print(f'Gradient vorher/nachher: {gradient_before:.4f} / {gradient_after:.4f}')
assert gradient_after < gradient_before * 0.5, 'Gradient sollte reduziert sein'
print('OK')

print()
print('=== Test 7: GUI-Fenster ===')
import tkinter as tk
from gui.postprocessing_window import PostProcessingWindow

root = tk.Tk()
root.withdraw()  # Hauptfenster unsichtbar

pp = PostProcessingWindow(root)
pp.window.withdraw()  # auch PP-Fenster unsichtbar fuer Test

# Synthetisches RGB-Bild laden
test_img = np.clip(base * 300, 0, None).astype(np.float32)  # "ADU"-Werte
pp._set_image(test_img, source_path=None)
assert pp.full_image is not None
assert pp.preview_base is not None
assert pp.is_rgb
assert pp.full_image.max() < 10.0, 'Normalisierung sollte grobe ADU-Werte skalieren'
# Ausgabe der Pipeline muss 0-1 sein (Clippt ueber 1 liegende Lichter)
_out_check = apply_visual(pp.full_image, pp._collect_adjustments())
assert _out_check.min() >= 0 and _out_check.max() <= 1.0
print(f'Geladen: full {pp.full_image.shape}, preview {pp.preview_base.shape}')

# Render ausfuehren
pp._render()
assert pp.photo is not None, 'PhotoImage sollte erstellt sein'
print('Render OK')

# Regler aendern + render
pp.black_var.set(0.05)
pp.midtones_var.set(0.3)
pp.saturation_var.set(1.5)
pp.scnr_var.set(0.5)
pp._render()
assert pp.photo is not None
print('Render mit Adjustments OK')

# Vorher/Nachher
pp._toggle_before_after()
assert pp.show_original is True
pp._render()
pp._toggle_before_after()
assert pp.show_original is False
print('Toggle OK')

# Auto-Stretch
pp._auto_stretch()
assert pp.black_var.get() > 0, 'Auto sollte Schwarzpunkt setzen'
print(f'Auto Schwarzpunkt: {pp.black_var.get():.4f}')

# Reset
pp._reset()
assert pp.black_var.get() == 0.0 and pp.saturation_var.get() == 1.0
print('Reset OK')

# Speichern (voll aufgeloest) ueber _save_array + apply_visual
adj = pp._collect_adjustments()
processed = apply_visual(pp.full_image, adj)
with tempfile.TemporaryDirectory() as tmp:
    for ext in ('.tiff', '.png'):
        fp = str(Path(tmp) / f'test{ext}')
        pp._save_array(processed, fp, ext)
        assert Path(fp).exists() and Path(fp).stat().st_size > 0
        # Zurueckladen und Form pruefen
        from core.image_loader import ImageLoader
        loaded, _ = ImageLoader.load_image(fp)
        assert loaded.shape == pp.full_image.shape[:2], f'Form nach Reload: {loaded.shape}'
    # FITS nur Graustufen
    mono_full = pp.full_image[:, :, 0]
    pp_mono = PostProcessingWindow(root)
    pp_mono.window.withdraw()
    pp_mono._set_image(mono_full, None)
    assert not pp_mono.is_rgb
    adj_m = pp_mono._collect_adjustments()
    processed_m = apply_visual(pp_mono.full_image, adj_m)
    fp = str(Path(tmp) / 'test.fits')
    pp_mono._save_array(processed_m, fp, '.fits')
    assert Path(fp).exists()
    # RGB-FITS sollte Fehler werfen
    try:
        pp._save_array(processed, str(Path(tmp) / 'rgb.fits'), '.fits')
        assert False, 'RGB-FITS sollte Fehler werfen'
    except ValueError:
        pass
    pp_mono.window.destroy()
print('Speichern OK (TIFF, PNG, FITS)')

# Mono: Farb-Regler deaktiviert?
# (State-Pruefung ueber cget)
pp2 = PostProcessingWindow(root)
pp2.window.withdraw()
pp2._set_image(mono_full, None)
sat_state = pp2.sliders['Sättigung'].cget('state')
assert sat_state == tk.DISABLED, f'Sättigung sollte bei Mono deaktiviert sein: {sat_state}'
pp2.window.destroy()
print('Mono-Deaktivierung OK')

pp.window.destroy()
root.destroy()
print('OK')

print()
print('=== Test 8: Hauptfenster-Integration ===')
import customtkinter as ctk
ctk.set_appearance_mode('dark')
from gui.main_window import MainWindow
root2 = ctk.CTk()
app = MainWindow(root2)
root2.update()
app._open_visual_postprocessing()
root2.update()
assert hasattr(app, '_pp_window') and app._pp_window is not None
# Zweiter Aufruf sollte bestehende Instanz wiederverwenden
first = app._pp_window
app._open_visual_postprocessing()
assert app._pp_window is first, 'Sollte gleiche Instanz wiederverwenden'
app._pp_window.window.destroy()
root2.destroy()
print('OK')

print()
print('=== ALLE TESTS BESTANDEN ===')
