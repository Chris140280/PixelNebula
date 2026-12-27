"""Test: Rotations-korrigierendes Alignment + Translation-Vorzeichenfix"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
import time

from core.alignment import StarAlignment
from core.quality import QualityAnalyzer

rng = np.random.default_rng(123)


def make_star_field(shape=(400, 500), n_stars=60, noise=0.02):
    img = np.clip(rng.normal(0.1, noise, shape), 0, None).astype(np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for _ in range(n_stars):
        x = rng.integers(15, shape[1] - 15)
        y = rng.integers(15, shape[0] - 15)
        b = rng.uniform(0.3, 1.0)
        sx = rng.uniform(1.5, 2.5)
        img += (b * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sx ** 2))).astype(np.float32)
    return np.clip(img, 0, None)


def rotate_translate(img, angle_deg, dx, dy):
    """Rotiert um das Bildzentrum und verschiebt (simuliert Feldrotation + Drift)"""
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (w, h))


def sharpness(stack):
    """Bewertet die Schärfe über FWHM und Sternenzahl"""
    qa = QualityAnalyzer(detection_threshold=0.1)
    q = qa.analyze_image(stack)
    return q.median_fwhm, q.star_count


print('=== Testdaten: 12 Frames mit Feldrotation ±4° + Drift ===')
base = make_star_field()
N = 12
angles = np.linspace(-4.0, 4.0, N)  # Feldrotation über die Serie
frames = []
true_params = []
for i in range(N):
    dx = rng.uniform(-3, 3)
    dy = rng.uniform(-3, 3)
    # Rauschen pro Frame
    noisy = np.clip(base + rng.normal(0, 0.01, base.shape).astype(np.float32), 0, None)
    frames.append(rotate_translate(noisy, angles[i], dx, dy))
    true_params.append((angles[i], dx, dy))

ref_fwhm, ref_stars = sharpness(base)
print(f'Referenz (einzelnes Frame): FWHM={ref_fwhm:.2f}, Sterne={ref_stars}')

aligner = StarAlignment()

print()
print('=== Test 1: Ohne Alignment (Kontrolle) ===')
stack_raw = np.mean(np.stack(frames), axis=0)
fwhm_raw, stars_raw = sharpness(stack_raw)
print(f'Unkorrigierter Stack: FWHM={fwhm_raw:.2f}, Sterne={stars_raw}')
assert fwhm_raw > ref_fwhm * 1.5, 'Unkorrigiert sollte unscharf sein'

print()
print('=== Test 2: Nur Translation (kann Rotation nicht korrigieren) ===')
t0 = time.time()
aligned_t, _m = aligner.align_simple_translation(frames)
stack_t = np.mean(np.stack(aligned_t), axis=0)
fwhm_t, stars_t = sharpness(stack_t)
print(f'Translations-Stack: FWHM={fwhm_t:.2f}, Sterne={stars_t} ({time.time()-t0:.1f}s)')

print()
print('=== Test 3: Rotations-Alignment ===')
t0 = time.time()
aligned_r, _m = aligner.align_with_rotation(frames, max_angle=10.0)
stack_r = np.mean(np.stack(aligned_r), axis=0)
fwhm_r, stars_r = sharpness(stack_r)
elapsed = time.time() - t0
print(f'Rotations-Stack: FWHM={fwhm_r:.2f}, Sterne={stars_r} ({elapsed:.1f}s für {N} Frames)')
print(f'Verbesserung FWHM: {fwhm_raw:.2f} -> {fwhm_r:.2f} (Faktor {fwhm_raw/max(fwhm_r,1e-6):.1f}x)')

assert len(aligned_r) == N, 'Alle Frames sollten aligned sein'
assert fwhm_r < fwhm_raw * 0.6, f'Rotation sollte deutlich schärfer sein: {fwhm_r} vs {fwhm_raw}'
assert fwhm_r < ref_fwhm * 1.5, f'Sollte nahe an Einzelbild-Schärfe sein: {fwhm_r} vs {ref_fwhm}'
# Verwischte Spuren erzeugen MEHR Fehl-Detektionen; scharfer Stack sollte
# nahe an der Referenz-Sternenzahl liegen und weniger als der Roh-Stack
assert stars_r <= stars_raw, 'Scharfer Stack sollte weniger Spur-Fehl detektionen haben'
assert stars_r >= ref_stars * 0.7, 'Sternenzahl sollte nahe an Referenz sein'
print('OK')

print()
print('=== Test 4: Geschätzte Winkel gegen Wahrheit ===')
# Winkel-Schätzung einzeln pruefen
ref_gray = aligner._to_gray_float(frames[0])
for i in (3, 6, 9):
    tgt_gray = aligner._to_gray_float(frames[i])
    est_angle, score = aligner.estimate_rotation_angle(ref_gray, tgt_gray, max_angle=10.0)
    # Frames[i] wurde um angles[i] gedreht relativ zu base; frames[0] um angles[0].
    # Relative Rotation frames[i] vs frames[0] = angles[i] - angles[0]
    # Korrektur muesste -(angles[i]-angles[0]) sein (vorzeichenabhaengig)
    rel = angles[i] - angles[0]
    print(f'Frame {i}: wahr rel. Rotation={rel:+.2f}°, geschätzte Korrektur={est_angle:+.2f}°, Score={score:.3f}')
    assert abs(abs(est_angle) - abs(rel)) < 0.5, f'Winkel-Schätzung zu ungenau: {est_angle} vs {rel}'
print('OK')

print()
print('=== Test 5: Translation-Vorzeichenfix (reine Translation) ===')
# Frames nur verschoben, nicht rotiert -> translation muss exakt ausrichten
frames_shift = []
for i in range(6):
    dx = rng.uniform(-8, 8)
    dy = rng.uniform(-8, 8)
    noisy = np.clip(base + rng.normal(0, 0.01, base.shape).astype(np.float32), 0, None)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    frames_shift.append(cv2.warpAffine(noisy, M, (base.shape[1], base.shape[0])))

aligned_s, _m = aligner.align_simple_translation(frames_shift)
stack_s = np.mean(np.stack(aligned_s), axis=0)
fwhm_s, stars_s = sharpness(stack_s)
print(f'Reine Translation korrigiert: FWHM={fwhm_s:.2f} (Referenz {ref_fwhm:.2f}), Sterne={stars_s}')
assert fwhm_s < ref_fwhm * 1.5, f'Translation-Fix funktioniert nicht: {fwhm_s} vs {ref_fwhm}'
print('OK')

print()
print('=== Test 6: Rotation-Alignment auf rotationsfreier Serie (Degradation?) ===')
aligned_nr, _m = aligner.align_with_rotation(frames_shift, max_angle=10.0)
stack_nr = np.mean(np.stack(aligned_nr), axis=0)
fwhm_nr, stars_nr = sharpness(stack_nr)
print(f'Rotations-Alignment auf reiner Translation: FWHM={fwhm_nr:.2f}')
assert fwhm_nr < ref_fwhm * 1.8, f'Sollte nicht degradieren: {fwhm_nr}'
print('OK')

print()
print('=== Test 7: RGB-Bilder ===')
base_rgb = np.stack([base, base * 0.9, base * 1.1], axis=2).astype(np.float32)
frames_rgb = []
for i in range(5):
    noisy = np.clip(base_rgb + rng.normal(0, 0.01, base_rgb.shape).astype(np.float32), 0, None)
    frames_rgb.append(rotate_translate(noisy, angles[i * 2], 2.0, -1.0))
aligned_rgb, _m = aligner.align_with_rotation(frames_rgb, max_angle=10.0)
assert len(aligned_rgb) == 5
assert aligned_rgb[1].shape == frames_rgb[1].shape
stack_rgb = np.mean(np.stack(aligned_rgb), axis=0)
# Schärfe auf Grau-Konvertierung
fwhm_rgb, _ = sharpness(np.mean(stack_rgb, axis=2))
print(f'RGB-Stack: FWHM={fwhm_rgb:.2f}')
assert fwhm_rgb < ref_fwhm * 1.8
print('OK')

print()
print('=== Test 8: Abbruch ===')
calls = [0]
def cancel():
    calls[0] += 1
    return calls[0] > 2  # nach 2 Pruefungen abbrechen
aligned_c, _m = aligner.align_with_rotation(frames, max_angle=10.0, cancel_check=cancel)
assert len(aligned_c) < N, 'Abbruch sollte Frames auslassen'
print(f'Abbruch nach {len(aligned_c)} Frames - OK')

print()
print('=== ALLE ROTATIONS-TESTS BESTANDEN ===')
