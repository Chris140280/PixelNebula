"""Funktionstest für PixelNebula Core-Module mit synthetischen Daten"""
import sys, os
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from pathlib import Path

OUT = Path(__import__('tempfile').mkdtemp(prefix='pn_test_'))
OUT.mkdir(exist_ok=True)


def make_star_field(shape=(200, 200), n_stars=40, noise=0.02, seed=0, shift=(0, 0), hot_pixels=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(0.1, noise, shape).astype(np.float32)
    img = np.clip(img, 0, None)
    for _ in range(n_stars):
        x = rng.integers(10, shape[1] - 10)
        y = rng.integers(10, shape[0] - 10)
        brightness = rng.uniform(0.3, 1.0)
        # Gaussian star
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        sx = rng.uniform(1.5, 3.0)
        star = brightness * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sx ** 2))
        img += star.astype(np.float32)
    if shift != (0, 0):
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        img = cv2.warpAffine(img, M, (shape[1], shape[0]))
    for _ in range(hot_pixels):
        x = rng.integers(0, shape[1])
        y = rng.integers(0, shape[0])
        img[y, x] = 5.0
    return np.clip(img, 0, None).astype(np.float32)


def save_tiff(img, path):
    data = np.clip(img / max(img.max(), 1e-6), 0, 1)
    cv2.imwrite(str(path), (data * 65535).astype(np.uint16))


print('=== Test-Dateien erzeugen ===')
files = []
for i in range(6):
    shift = (i * 0.7, i * -0.4)
    img = make_star_field(seed=i, shift=shift, hot_pixels=5 if i == 2 else 0)
    fp = OUT / f'light_{i}.tiff'
    save_tiff(img, fp)
    files.append(str(fp))

# HDR-Test: zwei Belichtungsgruppen
for i in range(3):
    img = make_star_field(seed=100 + i, shift=(i * 0.5, 0))
    fp = OUT / f'hdr_10s_{i}.tiff'
    save_tiff(img * 0.3, fp)
    files.append(str(fp))
for i in range(3):
    img = make_star_field(seed=200 + i, shift=(i * 0.5, 0))
    fp = OUT / f'hdr_60s_{i}.tiff'
    save_tiff(img, fp)
    files.append(str(fp))

print('=== Test 1: Winsorized Sigma Clipping ===')
from core.stacking import Stacker
imgs = [make_star_field(seed=i, shift=(i * 0.5, 0)) for i in range(5)]
# Satellit in einem Frame
imgs[2][50:52, :] += 3.0
res_w = Stacker.stack('winsorized_sigma_clip', imgs, sigma=2.0)
res_m = Stacker.stack('mean', imgs)
# Satelliten-Zeile sollte im Winsorized-Stack schwächer sein als im Mean
row_w = res_w[50:52, :].mean()
row_m = res_m[50:52, :].mean()
bg_w = res_w[150:160, :].mean()
bg_m = res_m[150:160, :].mean()
print(f'Satellitenzeile: winsorized={row_w:.4f} mean={row_m:.4f} (Hintergrund: {bg_w:.4f}/{bg_m:.4f})')
assert row_w < row_m, 'Winsorized sollte Satellit besser unterdrücken'
print('OK')

print('=== Test 2: Cosmetic Correction ===')
from core.cosmetic import CosmeticCorrector
img_hot = make_star_field(seed=42, hot_pixels=20)
cc = CosmeticCorrector(sigma=4.0, max_fraction=0.02)
corrected, n = cc.correct_image(img_hot)
print(f'Korrigierte Pixel: {n}')
assert n > 0, 'Hot-Pixel sollten gefunden werden'
assert corrected.max() < img_hot.max(), 'Höchster Hot-Pixel sollte reduziert sein'
print(f'Max vorher/nachher: {img_hot.max():.2f} / {corrected.max():.2f}')
print('OK')

print('=== Test 3: Noise/SNR ===')
from core.noise import compare_noise, format_noise_report
single = make_star_field(seed=1)
stacked = np.mean([make_star_field(seed=i) for i in range(9)], axis=0)
comp = compare_noise(single, stacked, num_frames=9)
print(format_noise_report(comp))
assert comp['improvement_factor'] > 1.5, 'Stacking sollte Rauschen reduzieren'
print('OK')

print('=== Test 4: PostProcessing ===')
from core.postprocessing import PostProcessor
img = make_star_field(seed=7) / 5.0  # dunkel
stretched = PostProcessor.stretch(img, method='arcsinh', stretch_factor=15)
assert stretched.max() > img.max(), 'Stretch sollte hellere Werte erzeugen'
bg, corrected_bg = PostProcessor.extract_background(img * 255, scale=31)
print(f'Hintergrund-Extraktion: bg mean={bg.mean():.2f}')
rgb = np.stack([img, img * 0.8, img * 1.2], axis=2)
neutral = PostProcessor.neutralize_background(np.clip(rgb, 0, 1))
ch_medians = [np.median(neutral[:, :, c]) for c in range(3)]
print(f'Kanal-Medians nach Neutralisierung: {ch_medians}')
assert max(ch_medians) - min(ch_medians) < 0.05, 'Hintergrund sollte neutralisiert sein'
print('OK')

print('=== Test 5: HDR Grouping & Merge ===')
from core.hdr import HDRGrouper
metas = [{'shutter': 10.0}] * 3 + [{'shutter': 60.0}] * 3 + [{'shutter': None}]
fps = ['a_10s.tiff'] * 3 + ['b_60s.tiff'] * 3 + ['c.tiff']
groups = HDRGrouper.group_frames(metas, fps)
print(f'Gruppen: {[(e, len(i)) for e, i in groups.items()]}')
assert len(groups) == 3, 'Sollte 3 Gruppen finden (10s, 60s, unbekannt)'
# Dateiname-Parsing
assert HDRGrouper.get_exposure(None, 'image_120s.tiff') == 120.0
assert HDRGrouper.get_exposure(None, 'image_500ms.tiff') == 0.5
stacks = {10.0: np.full((10, 10), 0.5, dtype=np.float32),
          60.0: np.full((10, 10), 1.0, dtype=np.float32)}
merged = HDRGrouper.merge_stacks(stacks)
print(f'HDR Merge Form: {merged.shape}, Mean: {merged.mean():.3f}')
print('OK')

print('=== Test 6: Comet Tracking ===')
from core.comet import CometTracker, CometStacker
# Realistisch: fixe Sterne in allen Frames, Komet wandert
rng = np.random.default_rng(999)
base_stars = make_star_field(seed=300, n_stars=30)
comet_imgs = []
comet_positions = []
for i in range(5):
    img = base_stars.copy()
    # leichtes Rauschen pro Frame
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    cx, cy = 50 + i * 10, 100 + i * 5
    yy, xx = np.mgrid[0:200, 0:200]
    comet = 2.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.5 ** 2))
    img = img + comet.astype(np.float32)
    comet_imgs.append(np.clip(img, 0, None))
    comet_positions.append((cx, cy))
tracker = CometTracker(template_size=32, search_radius=60)
tracked = tracker.track(comet_imgs, 0, comet_positions[0])
print(f'Tracked: {tracked}')
print(f'Erwartet: {comet_positions}')
for t, e in zip(tracked, comet_positions):
    assert t is not None
    assert abs(t[0] - e[0]) < 3 and abs(t[1] - e[1]) < 3, f'Tracking ungenau: {t} vs {e}'
aligned = CometStacker.align_on_comet(comet_imgs, tracked, 0)
combined = CometStacker.combine(aligned[0], aligned[0], comet_positions[0], radius=30)
assert combined.shape == aligned[0].shape
print('OK')

print('=== Test 7: Mosaik ===')
from core.mosaic import MosaicStacker
# Realistisch: ein großer Himmel, zwei überlappende Panels (50px Überlappung)
sky = make_star_field(seed=400, n_stars=150, shape=(150, 250))
panel_imgs = []
for i in range(4):
    # Panel A: linker Ausschnitt + Rauschen + kleiner Dither
    panel = sky[:, 0:150].copy()
    panel += np.random.default_rng(410 + i).normal(0, 0.01, panel.shape).astype(np.float32)
    panel_imgs.append(np.clip(panel, 0, None))
for i in range(4):
    # Panel B: rechter Ausschnitt (100px versetzt) + Rauschen
    panel = sky[:, 100:250].copy()
    panel += np.random.default_rng(420 + i).normal(0, 0.01, panel.shape).astype(np.float32)
    panel_imgs.append(np.clip(panel, 0, None))
offsets = MosaicStacker.compute_offsets(panel_imgs)
print(f'Offsets: {[(round(dx,1), round(dy,1)) for dx, dy in offsets]}')
panels = MosaicStacker.group_into_panels(offsets, threshold=75)
print(f'Panel-Gruppen: {[len(p) for p in panels]}')
assert len(panels) == 2, f'Sollte 2 Panels finden, fand {len(panels)}'
stacks = [np.mean([panel_imgs[i] for i in p], axis=0) for p in panels]
mosaic = MosaicStacker.stitch_panels(stacks)
print(f'Mosaik-Form: {mosaic.shape} (Panel: {stacks[0].shape})')
assert mosaic.shape[1] > 150, 'Mosaik sollte breiter als ein Panel sein'
print('OK')

print('=== Test 8: Master Library ===')
from core.master_library import MasterLibrary
import tempfile
with tempfile.TemporaryDirectory() as tmpdir:
    lib = MasterLibrary(library_dir=tmpdir)
    dark = make_star_field(seed=1) * 0.05
    path = lib.save_master('dark', dark, metadata={'camera': 'TestCam', 'exposure': 30})
    assert path and Path(path).exists(), 'Master sollte gespeichert sein'
    entries = lib.list_masters('dark')
    assert len(entries) == 1, 'Sollte 1 Eintrag listen'
    print(f'Eintrag: {entries[0]["name"]}, Kamera: {entries[0].get("camera")}')
    data, meta = lib.load_master(entries[0])
    assert data is not None and data.shape == dark.shape
    assert np.allclose(data, dark, atol=1e-4), 'Geladener Master sollte dem Original entsprechen'
    compatible = lib.find_compatible('dark', dark.shape)
    assert len(compatible) == 1
    assert lib.delete_master(entries[0])
    assert len(lib.list_masters('dark')) == 0
print('OK')

print('=== Test 9: Kompletter Prozessor-Workflow ===')
from core.processor import StackingProcessor
from core.project import Project

proj = Project(name='Test', light_files=files[:6])
proj.settings.align_enabled = True
proj.settings.align_method = 'translation'  # schneller & zuverlässig für Test
proj.settings.stack_method = 'winsorized_sigma_clip'
proj.settings.cosmetic_enabled = True
proj.settings.weight_by_quality = True
proj.settings.noise_report = True
proj.settings.post_enabled = True
proj.settings.post_stretch_method = 'arcsinh'
proj.settings.output_format = 'tiff'
proj.settings.output_stretch = False

processor = StackingProcessor()
processor.max_workers = 2
success = processor.process_project(proj, str(OUT / 'result_test.tiff'))
print(f'Workflow erfolgreich: {success}')
assert success, 'Workflow sollte erfolgreich sein'
assert (OUT / 'result_test.tiff').exists()
assert processor.result is not None
print(f'Ergebnis-Form: {processor.result.shape}')
assert processor.noise_comparison is not None, 'Rauschbericht sollte erstellt sein'
print('OK')

print('=== Test 10: Abbruch ===')
proj2 = Project(name='CancelTest', light_files=files[:6])
proj2.settings.align_enabled = False
p2 = StackingProcessor()
p2.request_cancel()
success2 = p2.process_project(proj2, str(OUT / 'result_cancel.tiff'))
print(f'Abgebrochener Lauf erfolgreich: {success2} (erwartet: False)')
assert not success2, 'Abbruch sollte zum Fehlschlag führen'
print('OK')

print('=== Test 11: HDR-Workflow ===')
proj3 = Project(name='HDRTest', light_files=files[6:])
proj3.settings.align_enabled = False
proj3.settings.hdr_enabled = True
proj3.settings.stack_method = 'mean'
p3 = StackingProcessor()
success3 = p3.process_project(proj3, str(OUT / 'result_hdr.tiff'))
print(f'HDR-Workflow erfolgreich: {success3}')
assert success3
print('OK')

print()
print('=== ALLE TESTS BESTANDEN ===')
