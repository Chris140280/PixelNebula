"""GPU-Modul Test: OpenCL-Kernel (Median/Sigma-Clip) gegen CPU-Referenzen"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import time

from core.gpu import GPUAccelerator, PYOPENCL_AVAILABLE

print(f'PyOpenCL verfuegbar: {PYOPENCL_AVAILABLE}')

gpu = GPUAccelerator()
print(f'GPU Info: {gpu.get_info()}')
if not gpu.available:
    print('SKIP: Keine OpenCL-GPU auf diesem System verfuegbar '
          '(z. B. CI-Runner ohne GPU-Treiber)')
    sys.exit(0)
print(f'Device: {gpu.device_name}')

rng = np.random.default_rng(42)


def make_images(n, shape=(400, 500)):
    imgs = []
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for i in range(n):
        img = rng.normal(0.1, 0.02, shape).astype(np.float32)
        for _ in range(30):
            x = rng.integers(5, shape[1] - 5)
            y = rng.integers(5, shape[0] - 5)
            b = rng.uniform(0.3, 1.0)
            img += (b * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8.0)).astype(np.float32)
        imgs.append(np.clip(img, 0, None))
    imgs[2][100:102, :] += 5.0  # Satellit
    imgs[3][50, 60] = 50.0      # Hot Pixel
    return imgs


def cpu_sigma_clip_reference(images, sigma=2.0, max_iter=5):
    stack = np.stack(images, axis=0).astype(np.float32)
    mean = stack.mean(axis=0)
    std = stack.std(axis=0)
    for _ in range(max_iter):
        lo, hi = mean - sigma * std, mean + sigma * std
        mask = (stack >= lo) & (stack <= hi)
        count = mask.sum(axis=0)
        safe = np.maximum(count, 1)
        new_mean = (stack * mask).sum(axis=0) / safe
        new_std = np.sqrt(((stack - new_mean) ** 2 * mask).sum(axis=0) / safe)
        if np.allclose(mean, new_mean, rtol=1e-5):
            mean, std = new_mean, new_std
            break
        mean, std = new_mean, new_std
    lo, hi = mean - sigma * std, mean + sigma * std
    mask = (stack >= lo) & (stack <= hi)
    count = mask.sum(axis=0)
    result = (stack * mask).sum(axis=0) / np.maximum(count, 1)
    return np.where(count > 0, result, mean)


print()
print('=== Test 1: Median (ungerade n=7) ===')
imgs = make_images(7)
t0 = time.time(); gpu_med = gpu.stack('median', imgs); t_gpu = time.time() - t0
t0 = time.time(); cpu_med = np.median(np.stack(imgs), axis=0); t_cpu = time.time() - t0
print(f'GPU: {t_gpu*1000:.1f} ms | CPU: {t_cpu*1000:.1f} ms')
assert gpu_med is not None and gpu_med.shape == imgs[0].shape
diff = np.abs(gpu_med - cpu_med).max()
print(f'Max Diff: {diff:.2e}')
assert diff < 1e-4
print('OK')

print()
print('=== Test 2: Median (gerade n=8) ===')
imgs8 = make_images(8)
gpu_med8 = gpu.stack('median', imgs8)
cpu_med8 = np.median(np.stack(imgs8), axis=0)
diff = np.abs(gpu_med8 - cpu_med8).max()
print(f'Max Diff: {diff:.2e}')
assert diff < 1e-4
print('OK')

print()
print('=== Test 3: Sigma Clip (GPU vs Stacker.stack_sigma_clip) ===')
from core.stacking import Stacker
cpu_mean = np.mean(np.stack(imgs), axis=0)
t0 = time.time(); gpu_sc = gpu.stack('sigma_clip', imgs, sigma=2.0); t_gpu = time.time() - t0
t0 = time.time(); cpu_sc = Stacker.stack_sigma_clip(imgs, sigma=2.0); t_cpu = time.time() - t0
print(f'GPU: {t_gpu*1000:.1f} ms | CPU: {t_cpu*1000:.1f} ms')
diff = np.abs(gpu_sc - cpu_sc)
frac_large = float((diff > 1e-4).mean())
mean_diff = float(diff.mean())
print(f'Mittlere Diff: {mean_diff:.2e} | Max Diff: {diff.max():.2e} | Anteil >1e-4: {frac_large*100:.3f}%')
assert mean_diff < 1e-5, f'GPU weicht von CPU-Semantik ab: {mean_diff}'
assert frac_large < 0.001
print(f'Satellitenzeile GPU: {gpu_sc[100:102, :].mean():.4f} (Mean: {cpu_mean[100:102, :].mean():.4f})')
print(f'Hot Pixel GPU: {gpu_sc[50, 60]:.4f} (Mean: {cpu_mean[50, 60]:.4f})')
print('OK')

print()
print('=== Test 4: CPU-Fallback-Faelle ===')
# Mean/Sum bleiben bewusst CPU
assert gpu.stack('mean', imgs) is None
assert gpu.stack('sum', imgs) is None
# Winsorized wird nicht unterstuetzt
assert gpu.stack('winsorized_sigma_clip', imgs) is None
# Zu kleine Bilder
small = [np.zeros((10, 10), dtype=np.float32) for _ in range(3)]
assert gpu.stack('median', small) is None
# Leere Liste
assert gpu.stack('median', []) is None
print('OK')

print()
print('=== Test 5: Chunking ===')
import core.gpu as gpu_mod
original_chunk = gpu_mod.CHUNK_ELEMS
gpu_mod.CHUNK_ELEMS = 500_000
big_imgs = make_images(5, shape=(400, 500))
gpu_big_med = gpu.stack('median', big_imgs)
cpu_big_med = np.median(np.stack(big_imgs), axis=0)
diff = np.abs(gpu_big_med - cpu_big_med).max()
print(f'Median ueber Chunks, Max Diff: {diff:.2e}')
assert diff < 1e-4
gpu_big_sc = gpu.stack('sigma_clip', big_imgs)
from core.stacking import Stacker
cpu_big_sc = Stacker.stack_sigma_clip(big_imgs, sigma=2.0)
mean_diff = float(np.abs(gpu_big_sc - cpu_big_sc).mean())
print(f'Sigma Clip ueber Chunks, mittlere Diff: {mean_diff:.2e}')
assert mean_diff < 1e-4
gpu_mod.CHUNK_ELEMS = original_chunk
print('OK')

print()
print('=== Test 6: Performance (20 x 512x512) ===')
perf_imgs = make_images(20, shape=(512, 512))
for method in ('median', 'sigma_clip'):
    t0 = time.time(); gpu.stack(method, perf_imgs); t_gpu = time.time() - t0
    stack = np.stack(perf_imgs)
    t0 = time.time()
    if method == 'median':
        np.median(stack, axis=0)
    else:
        Stacker.stack_sigma_clip(perf_imgs, sigma=2.0)
    t_cpu = time.time() - t0
    print(f'{method:12s} GPU: {t_gpu*1000:8.1f} ms | CPU: {t_cpu*1000:8.1f} ms | Faktor: {t_cpu/max(t_gpu,1e-9):.1f}x')

print()
print('=== ALLE GPU-TESTS BESTANDEN ===')
