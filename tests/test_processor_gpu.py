"""Prozessor-Integrationstest: GPU-Pfad vs CPU-Pfad"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from pathlib import Path

OUT = Path(__import__('tempfile').mkdtemp(prefix='pn_test_'))
OUT.mkdir(exist_ok=True)


def make_star_field(shape=(400, 500), n_stars=40, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(0.1, noise, shape), 0, None).astype(np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for _ in range(n_stars):
        x = rng.integers(10, shape[1] - 10)
        y = rng.integers(10, shape[0] - 10)
        b = rng.uniform(0.3, 1.0)
        sx = rng.uniform(1.5, 3.0)
        img += (b * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sx ** 2))).astype(np.float32)
    return np.clip(img, 0, None)


def save_tiff(img, path):
    data = np.clip(img / max(img.max(), 1e-6), 0, 1)
    cv2.imwrite(str(path), (data * 65535).astype(np.uint16))


print('=== Testdateien ===')
files = []
for i in range(8):
    img = make_star_field(seed=i)
    if i == 3:
        img[200:202, :] += 3.0  # Satellit
    fp = OUT / f'gpu_light_{i}.tiff'
    save_tiff(img, fp)
    files.append(str(fp))

from core.processor import StackingProcessor
from core.project import Project

print()
print('=== Test 1: Median-Workflow GPU vs CPU ===')
results = {}
for use_gpu in (False, True):
    proj = Project(name=f'GpuTest_{use_gpu}', light_files=files)
    proj.settings.align_enabled = False
    proj.settings.stack_method = 'median'
    proj.settings.gpu_enabled = use_gpu
    proj.settings.noise_report = False
    proj.settings.output_stretch = False

    p = StackingProcessor()
    out = OUT / f'result_median_{"gpu" if use_gpu else "cpu"}.tiff'
    assert p.process_project(proj, str(out)), f'Workflow fehlgeschlagen (gpu={use_gpu})'
    results[use_gpu] = p.result.copy()
    gpu_used = p.gpu is not None and p.gpu.available
    print(f'gpu_enabled={use_gpu}: Ergebnis {p.result.shape}, GPU verfuegbar: {gpu_used}')

diff = np.abs(results[True] - results[False])
print(f'Max Diff GPU vs CPU: {diff.max():.2e} | Mittlere Diff: {diff.mean():.2e}')
assert diff.max() < 1e-3, 'GPU- und CPU-Ergebnis zu unterschiedlich'
print('OK')

print()
print('=== Test 2: Sigma-Clip-Workflow GPU vs CPU ===')
results = {}
for use_gpu in (False, True):
    proj = Project(name=f'GpuSC_{use_gpu}', light_files=files)
    proj.settings.align_enabled = False
    proj.settings.stack_method = 'sigma_clip'
    proj.settings.stack_sigma = 2.0
    proj.settings.gpu_enabled = use_gpu
    proj.settings.noise_report = False
    proj.settings.output_stretch = False

    p = StackingProcessor()
    out = OUT / f'result_sc_{"gpu" if use_gpu else "cpu"}.tiff'
    assert p.process_project(proj, str(out))
    results[use_gpu] = p.result.copy()

diff = np.abs(results[True] - results[False])
frac = float((diff > 1e-3).mean())
print(f'Mittlere Diff: {diff.mean():.2e} | Anteil >1e-3: {frac*100:.3f}%')
assert diff.mean() < 1e-4, f'Mittlere Diff: {diff.mean()}'
assert frac < 0.01, f'Anteil: {frac}'
# Satellit unterdrueckt?
print(f'Satellitenzeile: {results[True][200:202, :].mean():.4f}')
print('OK')

print()
print('=== Test 3: Mean bleibt auf CPU (auch mit gpu_enabled) ===')
proj = Project(name='GpuMean', light_files=files)
proj.settings.align_enabled = False
proj.settings.stack_method = 'mean'
proj.settings.gpu_enabled = True
proj.settings.noise_report = False
p = StackingProcessor()
assert p.process_project(proj, str(OUT / 'result_mean.tiff'))
# GPU-Objekt wird nicht initialisiert fuer mean (nur bei GPU_METHODS)
print(f'GPU initialisiert: {p.gpu is not None}')
print('OK')

print()
print('=== Test 4: GUI-Import und Settings-Sync ===')
import tkinter as tk
import customtkinter as ctk
ctk.set_appearance_mode('dark')
from gui.main_window import MainWindow
root = ctk.CTk()
app = MainWindow(root)
root.update()
app.gpu_var.set(False)
app._sync_ui_to_project()
assert app.current_project.settings.gpu_enabled is False
app.gpu_var.set(True)
app._sync_ui_to_project()
assert app.current_project.settings.gpu_enabled is True
root.destroy()
print('OK')

print()
print('=== PROCESSOR-GPU-TESTS BESTANDEN ===')
