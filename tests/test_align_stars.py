"""
Test: Robust sternbasiertes Alignment (align_stars) mit außermittigem
Rotationszentrum + Translation + Skalierung, plus Masken-Stacking.
"""
import sys
import time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.spatial import cKDTree
from core.alignment import StarAlignment
from core.stacking import Stacker

rng = np.random.default_rng(42)
H, W = 900, 1400
FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        FAILURES.append(name)


def make_stars(n=250):
    xs = rng.uniform(60, W - 60, n)
    ys = rng.uniform(60, H - 60, n)
    flux = rng.power(0.6, n) * 4 + 0.3  # Peak-Amplituden 0.3..4.3 ueber bg=0.05
    return np.stack([xs, ys], axis=1), flux


def render(positions, fluxes, sigma=1.6, bg=0.05, noise=0.004):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = (bg + 0.03 * (xx / W) + 0.02 * (yy / H)).astype(np.float32)
    rad = int(np.ceil(sigma * 4))
    for (x, y), f in zip(positions, fluxes):
        ix, iy = int(round(x)), int(round(y))
        x0, x1 = max(0, ix - rad), min(W, ix + rad + 1)
        y0, y1 = max(0, iy - rad), min(H, iy + rad + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * sigma ** 2))
        img[y0:y1, x0:x1] += (f * g).astype(np.float32)
    img += rng.normal(0, noise, (H, W)).astype(np.float32)
    return img


def transform_points(pts, angle_deg, scale, center, translation):
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array(center, dtype=np.float64)
    t = np.array(translation, dtype=np.float64)
    return (pts - c) @ (scale * R).T + c + t


def measure_fwhm(img, positions, half=7):
    fwhms = []
    for x, y in positions:
        ix, iy = int(round(x)), int(round(y))
        if iy - half < 0 or iy + half >= img.shape[0] or ix - half < 0 or ix + half >= img.shape[1]:
            continue
        patch = img[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64)
        p = np.clip(patch - np.median(patch), 0, None)
        tot = p.sum()
        if tot <= 0:
            continue
        yy, xx = np.mgrid[0:2 * half + 1, 0:2 * half + 1]
        cy = (yy * p).sum() / tot
        cx = (xx * p).sum() / tot
        var = ((yy - cy) ** 2 * p).sum() / tot + ((xx - cx) ** 2 * p).sum() / tot
        fwhms.append(2.355 * np.sqrt(var / 2))
    return float(np.median(fwhms)) if fwhms else None


print("=== 1. Maskiertes Stacking (Unit) ===")
img_a = np.full((50, 50), 10.0, np.float32)
img_b = np.full((50, 50), 20.0, np.float32)
m_a = np.ones((50, 50), np.float32)
m_b = np.ones((50, 50), np.float32)
m_b[:, :25] = 0  # linke Haelfte ungueltig

res = Stacker.stack_mean([img_a, img_b], masks=[m_a, m_b])
check("mean maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 15.0))
res = Stacker.stack_median([img_a, img_b], masks=[m_a, m_b])
check("median maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 15.0))
res = Stacker.stack_sigma_clip([img_a, img_b], masks=[m_a, m_b])
check("sigma_clip maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 15.0))
res = Stacker.stack_winsorized_sigma_clip([img_a, img_b], masks=[m_a, m_b])
check("winsorized maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 15.0))
res = Stacker.stack_weighted([img_a, img_b], [1.0, 3.0], masks=[m_a, m_b])
check("weighted maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 17.5))
res = Stacker.stack_sum([img_a, img_b], masks=[m_a, m_b])
check("sum maskiert", np.allclose(res[:, :25], 10.0) and np.allclose(res[:, 25:], 30.0))

# All-invalid Pixel -> 0
m_a2 = m_a.copy(); m_a2[0, 0] = 0
m_b2 = m_b.copy(); m_b2[0, 0] = 0
res = Stacker.stack_mean([img_a, img_b], masks=[m_a2, m_b2])
check("all-invalid -> 0", res[0, 0] == 0.0)

# Unmaskierte Regression
res = Stacker.stack_mean([img_a, img_b])
check("mean unmaskiert (Regression)", np.allclose(res, 15.0))
res = Stacker.stack_sigma_clip([img_a, img_b])
check("sigma_clip unmaskiert (Regression)", np.allclose(res, 15.0))

print("\n=== 2. Sternbasiertes Alignment mit außermittigem Zentrum ===")
stars, fluxes = make_stars()
C = (250.0, 180.0)  # Rotationszentrum NICHT in der Bildmitte (Mitte waere 700,450)
ref = render(stars, fluxes)

params = [(-6.0, 1.001, (40, -30)), (4.5, 0.999, (-55, 25)), (8.0, 1.002, (15, 60)),
          (-3.0, 1.0, (-20, -45)), (1.5, 0.998, (70, 10)), (-8.0, 1.001, (0, 0))]
frames = [ref]
for ang, sc, tr in params:
    p = transform_points(stars, ang, sc, C, tr)
    frames.append(render(p, fluxes))

aligner = StarAlignment(num_stars=60)
t0 = time.time()
aligned, masks = aligner.align_stars(frames, reference_index=0)
dt = time.time() - t0
print(f"Alignment: {len(aligned)} Bilder, {len(masks)} Masken in {dt:.1f}s")
check("Anzahl Bilder/Masken", len(aligned) == len(frames) and len(masks) == len(frames))

# 2a. Transformationsgenauigkeit pro Frame (gegen Ground Truth)
ref_s, _ = aligner.detect_stars_with_flux(ref, 60)
for idx, (ang, sc, tr) in enumerate(params, start=1):
    tgt_s, _ = aligner.detect_stars_with_flux(frames[idx], 60)
    model = aligner.find_transform(ref_s, tgt_s)
    if model is None:
        check(f"Frame {idx}: Transformation gefunden", False)
        continue
    est_ang = np.degrees(model.rotation)
    # Erwartung: model bildet Frame->Ref ab = G^-1
    th = np.radians(-ang)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c = np.array(C); t = np.array(tr, dtype=np.float64)
    exp_scale = 1.0 / sc
    exp_trans = c - exp_scale * (R @ (c + t))
    ang_ok = abs(est_ang - (-ang)) < 0.3
    scale_ok = abs(model.scale - exp_scale) < 0.001
    trans_ok = np.allclose(model.translation, exp_trans, atol=1.5)
    check(f"Frame {idx}: Winkel {est_ang:+.2f}° (erw. {-ang:+.2f}°)", ang_ok)
    check(f"Frame {idx}: Scale {model.scale:.4f} (erw. {exp_scale:.4f})", scale_ok)
    check(f"Frame {idx}: Translation {model.translation} (erw. {exp_trans.round(1)})", trans_ok)

# 2b. End-to-End: Restfehler nach dem Warpen (Sternpositionen)
print("\n-- Restfehler nach Warp (Detektion auf aligned Bildern) --")
for idx in range(1, len(frames)):
    s, _ = aligner.detect_stars_with_flux(aligned[idx], 60)
    if len(s) < 5:
        check(f"Frame {idx}: Reste", False, "zu wenige Sterne detektiert")
        continue
    tree = cKDTree(s)
    d, _ = tree.query(ref_s)
    good = d < 3.0
    med = float(np.median(d[good])) if good.any() else 999.0
    check(f"Frame {idx}: medianer Restfehler {med:.2f}px ({int(good.sum())} Matches)",
          med < 1.0 and good.sum() >= 10)

# 2c. StackQualitaet: FWHM und Bildraender
test_stars = []
for i, (x, y) in enumerate(stars):
    if not (40 < x < W - 40 and 40 < y < H - 40):
        continue
    d = np.hypot(stars[:, 0] - x, stars[:, 1] - y)
    d[i] = 1e9
    if d.min() > 25 and fluxes[i] > np.percentile(fluxes, 60):
        test_stars.append((x, y))
test_stars = test_stars[:15]
print(f"Test-Sterne fuer FWHM: {len(test_stars)}")

stack_masked = Stacker.stack_mean(aligned, masks=masks)
stack_unmasked = Stacker.stack_mean(aligned)

fwhm_ref = measure_fwhm(ref, test_stars)
fwhm_stack = measure_fwhm(stack_masked, test_stars)
print(f"FWHM Referenz: {fwhm_ref:.2f}px, Stack maskiert: {fwhm_stack:.2f}px")
check("FWHM Stack <= 1.3x Referenz", fwhm_stack is not None and fwhm_stack < fwhm_ref * 1.3)

# Randstreifen: maskiert sollte dem Referenzbild entsprechen, unmaskiert abdunkeln
strip = slice(0, 15)
bg_masked_strip = float(stack_masked[:, strip].mean())
bg_unmasked_strip = float(stack_unmasked[:, strip].mean())
bg_ref_strip = float(ref[:, strip].mean())
print(f"Linker Randstreifen: maskiert={bg_masked_strip:.4f}, "
      f"unmaskiert={bg_unmasked_strip:.4f}, Referenz={bg_ref_strip:.4f}")
check("Rand: maskiert heller als unmaskiert", bg_masked_strip > bg_unmasked_strip * 1.05)
check("Rand: maskiert nahe Referenz",
      abs(bg_masked_strip - bg_ref_strip) < 0.25 * max(bg_ref_strip, 1e-6))

print("\n=== Ergebnis ===")
if FAILURES:
    print(f"{len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ALLE TESTS BESTANDEN")
