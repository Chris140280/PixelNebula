"""Integrationstest: Projekt-Roundtrip, Master-Bibliothek, Batch"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
from pathlib import Path
import tempfile

OUT = Path(__import__('tempfile').mkdtemp(prefix='pn_test_'))
OUT.mkdir(exist_ok=True)


def make_star_field(shape=(120, 120), n_stars=25, noise=0.02, seed=0):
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


print('=== Test A: Projekt-Roundtrip mit allen neuen Settings ===')
from core.project import Project, ProjectManager

proj = Project(name='Roundtrip', light_files=['a.tiff', 'b.tiff'])
s = proj.settings
s.stack_method = 'winsorized_sigma_clip'
s.weight_by_quality = True
s.cosmetic_enabled = True
s.cosmetic_sigma = 4.5
s.post_enabled = True
s.post_stretch_method = 'histogram'
s.post_stretch_factor = 25.0
s.post_background_extraction = True
s.post_background_scale = 75
s.post_color_calibration = True
s.hdr_enabled = True
s.comet_enabled = True
s.comet_x = 123.0
s.comet_y = 456.0
s.comet_radius = 150
s.mosaic_enabled = True
s.mosaic_panel_threshold = 0.7
s.max_workers = 4
s.noise_report = False
s.master_dark_file = '/some/path/master_dark.fits'

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / 'test.pnb'
    assert ProjectManager.save_project(proj, str(p))
    loaded = ProjectManager.load_project(str(p))
    assert loaded is not None
    ls = loaded.settings
    assert ls.stack_method == 'winsorized_sigma_clip'
    assert ls.weight_by_quality is True
    assert ls.cosmetic_enabled is True and ls.cosmetic_sigma == 4.5
    assert ls.post_enabled is True and ls.post_stretch_method == 'histogram'
    assert ls.post_stretch_factor == 25.0 and ls.post_background_scale == 75
    assert ls.post_color_calibration is True
    assert ls.hdr_enabled is True
    assert ls.comet_enabled is True and ls.comet_x == 123.0 and ls.comet_radius == 150
    assert ls.mosaic_enabled is True and ls.mosaic_panel_threshold == 0.7
    assert ls.max_workers == 4 and ls.noise_report is False
    assert ls.master_dark_file == '/some/path/master_dark.fits'
print('OK')

print('=== Test B: Master-Bibliotheks-Workflow im Processor ===')
from core.processor import StackingProcessor

# Kalibrierungsdateien erzeugen
bias_files, dark_files = [], []
for i in range(3):
    fp = OUT / f'bias_{i}.tiff'
    save_tiff(make_star_field(seed=600 + i, n_stars=0, noise=0.005) * 0.05, fp)
    bias_files.append(str(fp))
for i in range(3):
    fp = OUT / f'dark_{i}.tiff'
    save_tiff(make_star_field(seed=700 + i, n_stars=0, noise=0.01) * 0.1, fp)
    dark_files.append(str(fp))

light_files = []
for i in range(4):
    fp = OUT / f'lightB_{i}.tiff'
    save_tiff(make_star_field(seed=800 + i), fp)
    light_files.append(str(fp))

# Lauf 1: Mit Kalibrierung, Master-Dark in Bibliothek speichern
proj1 = Project(name='LibTest', light_files=light_files)
proj1.settings.calibration_enabled = True
proj1.settings.bias_files = bias_files
proj1.settings.dark_files = dark_files
proj1.settings.align_enabled = False
proj1.settings.stack_method = 'median'

p1 = StackingProcessor()
assert p1.process_project(proj1, str(OUT / 'result_lib1.tiff'))
assert p1.calibrator.master_dark is not None

lib_dir = OUT / 'test_library'
p1.master_library = type(p1.master_library)(library_dir=str(lib_dir))
path = p1.master_library.save_master('dark', p1.calibrator.master_dark,
                                     metadata={'num_frames': 3}, name='test_dark')
assert path and Path(path).exists()
print(f'Master gespeichert: {Path(path).name}')

# Lauf 2: Nur mit Bibliotheks-Master (keine Kalibrierungsdateien)
proj2 = Project(name='LibTest2', light_files=light_files)
proj2.settings.calibration_enabled = True
proj2.settings.master_dark_file = path
proj2.settings.align_enabled = False
proj2.settings.stack_method = 'median'

p2 = StackingProcessor()
assert p2.process_project(proj2, str(OUT / 'result_lib2.tiff'))
assert p2.calibrator.master_dark is not None, 'Master aus Bibliothek sollte geladen sein'
print('Master aus Bibliothek geladen und angewendet')
print('OK')

print('=== Test C: Batch-Warteschlange ===')
from core.batch import BatchQueue, JobStatus

proj3 = Project(name='BatchJob', light_files=light_files)
proj3.settings.align_enabled = False
proj3.settings.stack_method = 'mean'

bq = BatchQueue()
bq.processor_factory = lambda: StackingProcessor()
job = bq.add_job(proj3, str(OUT / 'result_batch.tiff'))

import threading, time
bq.start()
for _ in range(100):
    if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
        break
    time.sleep(0.1)
bq.stop()

print(f'Batch-Job Status: {job.status.value}')
assert job.status == JobStatus.COMPLETED, f'Batch fehlgeschlagen: {job.error_message}'
assert (OUT / 'result_batch.tiff').exists()
print('OK')

print()
print('=== INTEGRATIONSTESTS BESTANDEN ===')
