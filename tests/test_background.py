"""
Test: Astro-Stretch (stretch_astro) — Himmel soll schwarz werden statt grau.
Szenario: starker Himmelsgradient + kleiner heller Kern + schwacher Halo,
wie bei Light-Pollution-Aufnahmen.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
from core.stacking import Stacker
from core.processor import StackingProcessor

rng = np.random.default_rng(123)
H, W = 500, 700
FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


def make_frame():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Starker Himmelsgradient (Light Pollution): 0.02 .. 0.30
    img = 0.02 + 0.20 * (xx / W) + 0.08 * (yy / H)
    # Kleiner heller Kern (0.4% der Pixel)
    r2 = (xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2
    img += 3.0 * np.exp(-r2 / (2 * 10.0 ** 2))
    # Schwacher weiter Halo (~11% der Pixel)
    img += 0.10 * np.exp(-r2 / (2 * 60.0 ** 2))
    # Sterne
    for _ in range(120):
        x, y = rng.uniform(20, W - 20), rng.uniform(20, H - 20)
        f = rng.uniform(0.3, 3.0)
        ix, iy = int(x), int(y)
        gy, gx = np.mgrid[iy - 4:iy + 5, ix - 4:ix + 5]
        img[iy - 4:iy + 5, ix - 4:ix + 5] += f * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * 1.5 ** 2))
    img += rng.normal(0, 0.003, (H, W)).astype(np.float32)
    return img.astype(np.float32)


frames = [make_frame() for _ in range(8)]
mean_stack = np.mean(np.stack(frames), axis=0)

print("=== 1. Alter Stretch vs. neuer Astro-Stretch (Unit) ===")
old = Stacker.normalize_result(mean_stack, method='percentile')
new = Stacker.stretch_astro(mean_stack, black_percentile=25.0, white_percentile=99.9)

sky_mask = np.ones((H, W), bool)
yy, xx = np.mgrid[0:H, 0:W]
sky_mask[(xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2 < 120 ** 2] = False  # Kern/Halo ausschließen

old_sky = float(np.median(old[sky_mask]))
new_sky = float(np.median(new[sky_mask]))
print(f"Himmel-Median: alt={old_sky:.3f}, neu={new_sky:.3f}")
check("Alter Stretch macht Himmel grau (>0.25)", old_sky > 0.25, f"({old_sky:.3f})")
check("Neuer Stretch: Himmel dunkel (<0.15)", new_sky < 0.15, f"({new_sky:.3f})")
check("Neuer Stretch deutlich dunkler als alter", new_sky < old_sky * 0.6)

# Halo soll sichtbar bleiben
halo_ring = (((xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2 > 80 ** 2) &
             ((xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2 < 120 ** 2))
new_halo = float(np.median(new[halo_ring]))
old_halo = float(np.median(old[halo_ring]))
print(f"Halo-Median: alt={old_halo:.3f}, neu={new_halo:.3f}")
check("Halo im neuen Stretch sichtbar (>0.1)", new_halo > 0.1, f"({new_halo:.3f})")

# Kern bleibt hell
core = ((xx - W * 0.5) ** 2 + (yy - H * 0.5) ** 2 < 8 ** 2)
check("Kern bleibt hell (>=0.9)", float(np.median(new[core])) >= 0.9,
      f"({float(np.median(new[core])):.3f})")
check("Ausgabe 0-1", new.min() >= 0.0 and new.max() <= 1.0)

print("\n=== 2. RGB: Hintergrund-Neutralisierung pro Kanal ===")
rgb = np.stack([mean_stack * 1.6 + 0.05, mean_stack * 1.0, mean_stack * 0.7], axis=2)
rgb_stretched = Stacker.stretch_astro(rgb, black_percentile=25.0, white_percentile=99.9)
sky_rgb = [float(np.median(rgb_stretched[:, :, c][sky_mask])) for c in range(3)]
print(f"Himmel-Median pro Kanal: R={sky_rgb[0]:.3f} G={sky_rgb[1]:.3f} B={sky_rgb[2]:.3f}")
check("RGB-Himmel pro Kanal dunkel", all(v < 0.15 for v in sky_rgb))
check("RGB-Himmel farbneutral (Kanäle ähnlich)",
      max(sky_rgb) - min(sky_rgb) < 0.08)

print("\n=== 3. Processor-Integration (stack_images) ===")
proc = StackingProcessor()
proc.images = frames
proc.filepaths = [f"frame_{i}.tiff" for i in range(len(frames))]
proc.metadata = [{} for _ in frames]

result = proc.stack_images(method='mean', normalize=True,
                           subtract_background=True, background_percentile=25.0,
                           white_percentile=99.9, use_gpu=False)
check("stack_images liefert Ergebnis", result is not None)
if result is not None:
    res_sky = float(np.median(result[sky_mask]))
    print(f"Prozessor-Ergebnis Himmel-Median: {res_sky:.3f}, Max={result.max():.3f}")
    check("Prozessor: Himmel dunkel (<0.15)", res_sky < 0.15, f"({res_sky:.3f})")
    check("Prozessor: Ausgabe 0-1", result.min() >= 0.0 and result.max() <= 1.0)
    check("Prozessor: Kern hell", float(np.median(result[core])) >= 0.9)

# ohne Hintergrundabzug: Schwarzpunkt = 0.5 Percentile
proc2 = StackingProcessor()
proc2.images = frames
proc2.filepaths = [f"frame_{i}.tiff" for i in range(len(frames))]
proc2.metadata = [{} for _ in frames]
result2 = proc2.stack_images(method='mean', normalize=True,
                             subtract_background=False, use_gpu=False)
if result2 is not None:
    res2_sky = float(np.median(result2[sky_mask]))
    print(f"Ohne BG-Abzug Himmel-Median: {res2_sky:.3f}")
    check("Ohne BG-Abzug: Himmel immer noch deutlich dunkler als alter Stretch",
          res2_sky < old_sky * 0.8, f"({res2_sky:.3f} vs alt {old_sky:.3f})")

# normalize=False + Pedestal
proc3 = StackingProcessor()
proc3.images = frames
proc3.filepaths = [f"frame_{i}.tiff" for i in range(len(frames))]
proc3.metadata = [{} for _ in frames]
result3 = proc3.stack_images(method='mean', normalize=False,
                             subtract_background=True, background_percentile=25.0,
                             use_gpu=False)
if result3 is not None:
    ped_sky = float(np.median(result3[sky_mask]))
    raw_sky = float(np.median(mean_stack[sky_mask]))
    print(f"Nur Pedestal: Himmel {raw_sky:.4f} -> {ped_sky:.4f}")
    check("Pedestal ziehen senkt Himmel deutlich", ped_sky < raw_sky * 0.5,
          f"({raw_sky:.4f} -> {ped_sky:.4f})")

print("\n=== Ergebnis ===")
if FAILURES:
    print(f"{len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ALLE TESTS BESTANDEN")
