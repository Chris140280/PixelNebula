"""
Synthetische Tests fuer core/astro_tools.py und core/image_loader.py (PixelNebula).
Liegt in tests/ im Repo.

Ausfuehrung:
    py tests/test_astro_tools.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

from core.astro_tools import AstroTools
from core.image_loader import ImageLoader

RESULTS = []
FWHM_FACTOR = 2.3548200450309493


def check(name, condition, detail=""):
    ok = bool(condition)
    RESULTS.append((name, ok))
    status = "PASS" if ok else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f"  ({detail})"
    print(line, flush=True)
    return ok


def make_star_image(shape=(200, 200), n_stars=12, sigma=1.5, noise=0.005,
                    bg=0.1, seed=42, min_dist=25.0, margin=20.0):
    """Erzeugt ein synthetisches Sternfeld (Gauss-Sterne auf flachem Hintergrund)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full(shape, bg, dtype=np.float32)
    positions = []
    attempts = 0
    while len(positions) < n_stars and attempts < 5000:
        attempts += 1
        x = float(rng.uniform(margin, w - margin))
        y = float(rng.uniform(margin, h - margin))
        if all((x - px) ** 2 + (y - py) ** 2 >= min_dist ** 2 for px, py in positions):
            positions.append((x, y))
    amplitudes = []
    for (x, y) in positions:
        amp = float(rng.uniform(0.3, 1.0))
        amplitudes.append(amp)
        img += (amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma ** 2))).astype(np.float32)
    if noise > 0:
        img += rng.normal(0.0, noise, shape).astype(np.float32)
    return img, positions, amplitudes, sigma


def flat_region_mask(shape, positions, min_dist):
    """Maske aller Pixel, die weiter als min_dist von allen Sternen entfernt sind."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.ones(shape, dtype=bool)
    for (x, y) in positions:
        mask &= ((xx - x) ** 2 + (yy - y) ** 2) > min_dist ** 2
    return mask


def mean_star_peak(img, positions, bg=0.1, r=2):
    """Mittlere Peak-Amplitude (Max im 5x5-Fenster minus Hintergrund) ueber alle Sterne."""
    peaks = []
    for (x, y) in positions:
        xi, yi = int(round(x)), int(round(y))
        cut = img[yi - r:yi + r + 1, xi - r:xi + r + 1].astype(np.float64)
        peaks.append(float(cut.max()) - bg)
    return float(np.mean(peaks))


def star_flux(img, x, y, r=8, bg=0.1):
    """Summierter Fluss (ueber Hintergrund) im Fenster um einen Stern."""
    h, w = img.shape
    xi, yi = int(round(x)), int(round(y))
    cut = img[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].astype(np.float64)
    return float(np.clip(cut - bg, 0, None).sum())


# =====================================================================
print("== detect_stars ==")
img, positions, amps, sigma = make_star_image()
true_fwhm = FWHM_FACTOR * sigma
stars = AstroTools.detect_stars(img, fwhm=3.0, threshold_sigma=5.0, max_stars=200)

keys_ok = all(k in stars for k in ('x', 'y', 'flux', 'fwhm'))
n_det = len(stars['x']) if keys_ok else 0
matched = 0
fwhm_matches = []
if keys_ok and n_det > 0:
    det = np.stack([stars['x'], stars['y']], axis=1).astype(np.float64)
    for (x, y) in positions:
        d = np.sqrt(((det - [x, y]) ** 2).sum(axis=1))
        i = int(np.argmin(d))
        if d[i] <= 1.0:
            matched += 1
            fwhm_matches.append(float(stars['fwhm'][i]))

check("detect_stars: Keys und Arrays", keys_ok and n_det > 0, f"{n_det} Sterne detektiert")
check("detect_stars: Positionen (+/-1px)", matched == len(positions),
      f"{matched}/{len(positions)} gefunden")
if fwhm_matches:
    med_fwhm = float(np.median(fwhm_matches))
    check("detect_stars: FWHM (+/-25%)", abs(med_fwhm - true_fwhm) / true_fwhm <= 0.25,
          f"median={med_fwhm:.2f}, true={true_fwhm:.2f}")
else:
    check("detect_stars: FWHM (+/-25%)", False, "keine Matches")

# =====================================================================
print("== star_mask ==")
mask = AstroTools.star_mask(img, stars=stars, radius=10.0, softness=2.0)
at_stars = [float(mask[int(round(y)), int(round(x))]) for (x, y) in positions]
flat18 = flat_region_mask(img.shape, positions, 18.0)
check("star_mask: Maxima an Sternpositionen",
      mask.dtype == np.float32 and mask.shape == img.shape
      and min(at_stars) > 0.9 and float(mask.max()) <= 1.0
      and float(mask[flat18].max()) < 0.05,
      f"min@Stern={min(at_stars):.2f}, max flach={float(mask[flat18].max()):.3f}")

# =====================================================================
print("== remove_stars ==")
clean = AstroTools.remove_stars(img, mask=mask, inpaint_radius=4)
flux_before = float(np.mean([star_flux(img, x, y) for (x, y) in positions]))
flux_after = float(np.mean([star_flux(clean, x, y) for (x, y) in positions]))
reduction = 1.0 - flux_after / max(flux_before, 1e-12)
bg_diff = abs(float(clean[flat18].mean()) - float(img[flat18].mean()))
disk_means = []
for (x, y) in positions:
    xi, yi = int(round(x)), int(round(y))
    disk_means.append(float(clean[yi - 5:yi + 6, xi - 5:xi + 6].mean()))
check("remove_stars: Sternfluss um >80% reduziert", reduction > 0.8,
      f"Reduktion={reduction * 100:.1f}%")
check("remove_stars: Hintergrund erhalten", bg_diff < 0.01, f"Diff={bg_diff:.4f}")
check("remove_stars: Inpaint-Gebiet auf Hintergrundniveau",
      abs(float(np.mean(disk_means)) - 0.1) < 0.02,
      f"Mittel={float(np.mean(disk_means)):.4f}")

# =====================================================================
print("== Gradient ==")
h, w = 200, 200
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
rng = np.random.default_rng(7)
gradient = 0.05 + 0.25 * (xx / w) + 0.15 * (yy / h)
img_g = (gradient + rng.normal(0, 0.003, (h, w))).astype(np.float32)
g_stars = [(40.0, 60.0), (150.0, 120.0), (100.0, 170.0)]
for (sx, sy) in g_stars:
    img_g += (0.8 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
flat_g = flat_region_mask((h, w), g_stars, 15.0)
std_orig_bg = float(np.std(img_g[flat_g]))
for method in ('median', 'gaussian', 'polynomial'):
    corrected, bg_est = AstroTools.remove_gradient(img_g, scale=50, method=method, degree=3)
    std_corr_bg = float(np.std(corrected[flat_g]))
    check(f"remove_gradient[{method}]: Rest-Struktur < 30%",
          bg_est.shape == img_g.shape and std_corr_bg < 0.3 * std_orig_bg,
          f"std {std_orig_bg:.4f} -> {std_corr_bg:.4f}")

# =====================================================================
print("== Denoise ==")
img_n, pos_n, amps_n, _ = make_star_image(n_stars=6, noise=0.02, seed=123)
flat_n = flat_region_mask(img_n.shape, pos_n, 12.0)
std_before = float(np.std(img_n[flat_n]))
peak_before = mean_star_peak(img_n, pos_n)

den_nlm = AstroTools.denoise_nlm(img_n, strength=10.0)
std_nlm = float(np.std(den_nlm[flat_n]))
peak_nlm = mean_star_peak(den_nlm, pos_n)
check("denoise_nlm: Rausch-Std um >30% reduziert", std_nlm < 0.7 * std_before,
      f"{std_before:.4f} -> {std_nlm:.4f}")
check("denoise_nlm: Sterne erhalten", peak_nlm > 0.6 * peak_before,
      f"Peak {peak_before:.3f} -> {peak_nlm:.3f}")

den_ms = AstroTools.denoise_multiscale(img_n)
std_ms = float(np.std(den_ms[flat_n]))
peak_ms = mean_star_peak(den_ms, pos_n)
check("denoise_multiscale: Rausch-Std um >30% reduziert", std_ms < 0.7 * std_before,
      f"{std_before:.4f} -> {std_ms:.4f}")
check("denoise_multiscale: Sterne erhalten", peak_ms > 0.5 * peak_before,
      f"Peak {peak_before:.3f} -> {peak_ms:.3f}")

# =====================================================================
print("== Deconvolution ==")
h = w = 101
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
star = (0.05 + 1.0 * np.exp(-((xx - 50) ** 2 + (yy - 50) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
blurred = cv2.GaussianBlur(star, (0, 0), 2.0)
star_pos = {'x': np.array([50.0]), 'y': np.array([50.0])}
fwhm_before = AstroTools.measure_fwhm(blurred, stars=star_pos)
dec = AstroTools.deconvolve_rl(blurred, psf_sigma=2.0, iterations=15)
fwhm_after = AstroTools.measure_fwhm(dec, stars=star_pos)
check("deconvolve_rl: FWHM verkleinert", 0 < fwhm_after < 0.9 * fwhm_before,
      f"{fwhm_before:.2f} -> {fwhm_after:.2f}")
check("deconvolve_rl: Peak erhoeht", float(dec.max()) > float(blurred.max()),
      f"{float(blurred.max()):.3f} -> {float(dec.max()):.3f}")

# =====================================================================
print("== unsharp_mask ==")
img_s, pos_s, amps_s, _ = make_star_image(n_stars=6, noise=0.002, seed=5)
sharp = AstroTools.unsharp_mask(img_s, radius=2.0, amount=1.0)
peak_b = mean_star_peak(img_s, pos_s)
peak_a = mean_star_peak(sharp, pos_s)
check("unsharp_mask: Peak-Amplitude erhoeht", peak_a > peak_b * 1.1,
      f"{peak_b:.3f} -> {peak_a:.3f}")
ones = np.ones(img_s.shape, dtype=np.float32)
sharp_prot = AstroTools.unsharp_mask(img_s, radius=2.0, amount=1.0, protect_mask=ones)
check("unsharp_mask: protect_mask schwaecht ab", np.allclose(sharp_prot, img_s, atol=1e-6))

# =====================================================================
print("== clahe ==")
h = w = 128
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
rng = np.random.default_rng(11)
img_c = np.zeros((h, w), dtype=np.float32)
img_c[:, :64] = 0.05 + 0.02 * (yy[:, :64] / h) + rng.normal(0, 0.004, (h, 64))
img_c[:, 64:] = 0.5 + 0.1 * (xx[:, 64:] / w) + rng.normal(0, 0.01, (h, 64))
img_c = img_c.astype(np.float32)
out_c = AstroTools.clahe(img_c, clip_limit=2.0, tile_grid=(8, 8))
std_dark_b = float(np.std(img_c[:, :64]))
std_dark_a = float(np.std(out_c[:, :64]))
check("clahe: lokaler Kontrast steigt (dunkle Region)",
      std_dark_a > std_dark_b * 1.2,
      f"{std_dark_b:.4f} -> {std_dark_a:.4f}")
rgb_c = np.stack([img_c, img_c * 0.8, img_c * 0.6], axis=2).astype(np.float32)
out_rgb_c = AstroTools.clahe(rgb_c)
check("clahe: RGB-Form erhalten", out_rgb_c.shape == rgb_c.shape,
      f"shape={out_rgb_c.shape}")

# =====================================================================
print("== curves ==")
pts = [(0.25, 0.5), (0.5, 0.75), (0.75, 0.9)]
ramp = np.tile(np.linspace(0, 1, 257, dtype=np.float32), (4, 1))
out_cur = AstroTools.curves(ramp, pts)
ok_cur = True
details = []
for (x, y) in [(0.0, 0.0)] + pts + [(1.0, 1.0)]:
    col = int(round(x * 256))
    val = float(out_cur[0, col])
    details.append(f"{x}->{val:.3f}")
    if abs(val - y) > 1e-5:
        ok_cur = False
check("curves: Stuetzstellen korrekt abgebildet", ok_cur, ", ".join(details))

# =====================================================================
print("== histogram_stretch ==")
vals = np.array([[0.1, 0.3, 0.5, 0.9]], dtype=np.float32)
out_ht = AstroTools.histogram_stretch(vals, black=0.1, mid=0.3, white=0.9)
check("histogram_stretch: black->0", abs(float(out_ht[0, 0])) <= 0.02,
      f"{float(out_ht[0, 0]):.4f}")
check("histogram_stretch: white->1", abs(float(out_ht[0, 3]) - 1.0) <= 0.02,
      f"{float(out_ht[0, 3]):.4f}")
check("histogram_stretch: mid->0.5 (+/-0.02)", abs(float(out_ht[0, 1]) - 0.5) <= 0.02,
      f"{float(out_ht[0, 1]):.4f}")

# =====================================================================
print("== arcsinh_stretch ==")
ramp2 = np.tile(np.linspace(0, 1, 100, dtype=np.float32), (2, 1))
out_as = AstroTools.arcsinh_stretch(ramp2, black=0.1, factor=10.0)
row = out_as[0]
inp = ramp2[0]
order = np.argsort(inp, kind='stable')
sorted_in = inp[order]
sorted_out = row[order]
# Gesamtverlauf nicht-fallend (unterhalb black wird per Spezifikation auf 0 geclippt)
mono = bool(np.all(np.diff(sorted_out) >= 0))
# Oberhalb des Schwarzpunkts streng steigend
above = sorted_in > 0.1
mono_strict = bool(np.all(np.diff(sorted_out[above]) > 0))
check("arcsinh_stretch: monoton steigend", mono and mono_strict)
vals_in = np.array([[0.0, 0.1, 0.2, 0.5, 0.9, 1.0]], dtype=np.float32)
out_asv = AstroTools.arcsinh_stretch(vals_in, black=0.1, factor=10.0)
check("arcsinh_stretch: black->0", abs(float(out_asv[0, 1])) < 1e-6,
      f"{float(out_asv[0, 1]):.2e}")
out_asw = AstroTools.arcsinh_stretch(vals_in, black=0.1, factor=10.0, white=0.9)
check("arcsinh_stretch: white->1 (normiert)", abs(float(out_asw[0, 4]) - 1.0) < 1e-5,
      f"{float(out_asw[0, 4]):.6f}")

# =====================================================================
print("== sigma_clip_stats ==")
rng = np.random.default_rng(3)
img_st = rng.normal(0.1, 0.01, (100, 100)).astype(np.float32)
img_st[10, 10] = 5.0
img_st[20, 20] = -3.0
img_st[30, 30] = 4.0
img_st[40, 40] = 6.0
stats = AstroTools.sigma_clip_stats(img_st, sigma=3.0)
check("sigma_clip_stats: robust gegen Ausreisser",
      abs(stats['mean'] - 0.1) < 0.005 and abs(stats['std'] - 0.01) < 0.005
      and stats['max'] < 1.0 and stats['min'] > -1.0,
      f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
      f"min={stats['min']:.3f}, max={stats['max']:.3f}")

# =====================================================================
print("== histogram ==")
counts, edges = AstroTools.histogram(img, bins=256)
check("histogram: counts summieren zur Pixelzahl (2D)",
      int(counts.sum()) == img.size, f"{int(counts.sum())} vs {img.size}")
rgb_img = np.stack([img, img * 0.5, img * 0.2], axis=2).astype(np.float32)
counts_rgb, _ = AstroTools.histogram(rgb_img, bins=256)
check("histogram: counts summieren zur Pixelzahl (RGB gemittelt)",
      int(counts_rgb.sum()) == img.shape[0] * img.shape[1],
      f"{int(counts_rgb.sum())} vs {img.shape[0] * img.shape[1]}")
counts_ch, _ = AstroTools.histogram(rgb_img, bins=256, channel=0)
check("histogram: counts summieren zur Pixelzahl (Kanal)",
      int(counts_ch.sum()) == img.shape[0] * img.shape[1],
      f"{int(counts_ch.sum())} vs {img.shape[0] * img.shape[1]}")

# =====================================================================
print("== RGB-Robustheit (Smoke) ==")
rgb = np.stack([img_s, img_s * 0.8, img_s * 0.6], axis=2).astype(np.float32)
st_rgb = AstroTools.detect_stars(rgb)
check("RGB: detect_stars", len(st_rgb['x']) > 0
      and st_rgb['x'].shape == st_rgb['y'].shape == st_rgb['flux'].shape == st_rgb['fwhm'].shape)
m_rgb = AstroTools.star_mask(rgb, stars=st_rgb)
check("RGB: star_mask 2D float32", m_rgb.shape == img_s.shape and m_rgb.dtype == np.float32)
r_rgb = AstroTools.remove_stars(rgb, mask=m_rgb)
check("RGB: remove_stars Form", r_rgb.shape == rgb.shape and r_rgb.dtype == np.float32)
g_rgb = AstroTools.extract_gradient(rgb, scale=30, method='median')
check("RGB: extract_gradient Form", g_rgb.shape == rgb.shape)
c_rgb, bg_rgb = AstroTools.remove_gradient(rgb, scale=30)
check("RGB: remove_gradient Tuple", c_rgb.shape == rgb.shape and bg_rgb.shape == rgb.shape)
b_rgb = AstroTools.denoise_bilateral(rgb)
check("RGB: denoise_bilateral Form", b_rgb.shape == rgb.shape)
u_rgb = AstroTools.unsharp_mask(rgb)
check("RGB: unsharp_mask Form", u_rgb.shape == rgb.shape)
ht_rgb = AstroTools.histogram_stretch(rgb, black=0.05, mid=0.3, white=0.9)
check("RGB: histogram_stretch Form", ht_rgb.shape == rgb.shape)
as_rgb = AstroTools.arcsinh_stretch(rgb, black=0.05)
check("RGB: arcsinh_stretch Form", as_rgb.shape == rgb.shape)
cu_rgb = AstroTools.curves(rgb, [(0.5, 0.7)])
check("RGB: curves Form", cu_rgb.shape == rgb.shape)
red_rgb = AstroTools.reduce_stars(rgb, amount=0.5, mask=m_rgb)
check("RGB: reduce_stars Form", red_rgb.shape == rgb.shape)

# =====================================================================
print("== image_loader ==")
from PIL import Image
from astropy.io import fits

tmp = Path(tempfile.mkdtemp(prefix="pn_test_"))
rng = np.random.default_rng(9)

# RGB-TIFF (8-bit) erzeugen
rgb_u8 = (rng.random((40, 50, 3)) * 255).astype(np.uint8)
tiff_path = tmp / "rgb_test.tiff"
Image.fromarray(rgb_u8).save(tiff_path)

data_c, meta_c = ImageLoader.load_image(str(tiff_path), preserve_color=True)
check("loader: preserve_color laedt RGB-TIFF als (H,W,3)",
      data_c.shape == (40, 50, 3) and data_c.dtype == np.float32,
      f"shape={data_c.shape}, dtype={data_c.dtype}")
check("loader: preserve_color Werte 0..1 und korrekt",
      float(data_c.min()) >= 0.0 and float(data_c.max()) <= 1.0
      and np.allclose(data_c, rgb_u8.astype(np.float32) / 255.0, atol=1e-6))

data_g, _ = ImageLoader.load_image(str(tiff_path))
check("loader: Default bleibt Graustufen", data_g.shape == (40, 50),
      f"shape={data_g.shape}")
check("loader: Default mittelt Kanaele",
      np.allclose(data_g, rgb_u8.astype(np.float32).mean(axis=2) / 255.0, atol=1e-6))

# PNG
png_path = tmp / "rgb_test.png"
Image.fromarray(rgb_u8).save(png_path)
d_png, _ = ImageLoader.load_image(str(png_path), preserve_color=True)
check("loader: preserve_color PNG als (H,W,3)", d_png.shape == (40, 50, 3),
      f"shape={d_png.shape}")
d_png_g, _ = ImageLoader.load_image(str(png_path))
check("loader: PNG Default Graustufen", d_png_g.shape == (40, 50),
      f"shape={d_png_g.shape}")

# FITS-Roundtrip mit Header
arr = rng.random((30, 30)).astype(np.float32)
fits_path = tmp / "roundtrip.fits"
header = {'OBJECT': 'M42', 'EXPTIME': 120.0, 'FILTER': 'HA'}
ok_save = ImageLoader.save_image(arr, str(fits_path), format='fits', header=header)
data_f, meta_f = ImageLoader.load_image(str(fits_path))
hdr = meta_f.get('header', {})
check("loader: FITS-Roundtrip mit Header",
      ok_save and data_f.shape == (30, 30)
      and hdr.get('OBJECT') == 'M42'
      and abs(float(hdr.get('EXPTIME', -1)) - 120.0) < 1e-6
      and hdr.get('FILTER') == 'HA',
      f"OBJECT={hdr.get('OBJECT')}, EXPTIME={hdr.get('EXPTIME')}, FILTER={hdr.get('FILTER')}")
# Default-FITS-Laden liefert Rohwerte (uint16-Skala) -> gegen arr*65535 pruefen
check("loader: FITS-Roundtrip Werte (uint16-Skala)",
      np.allclose(data_f, arr * 65535.0, atol=2.0))

# FITS RGB (H,W,3) via save_image
rgb_f = rng.random((20, 25, 3)).astype(np.float32)
fits_rgb = tmp / "rgb_hwc.fits"
ImageLoader.save_image(rgb_f, str(fits_rgb), format='fits')
d1, _ = ImageLoader.load_image(str(fits_rgb), preserve_color=True)
check("loader: FITS (H,W,3) als RGB geladen",
      d1.shape == (20, 25, 3) and np.allclose(d1, rgb_f, atol=1e-3),
      f"shape={d1.shape}")

# FITS RGB (3,H,W) direkt erzeugen
fits_chw = tmp / "rgb_chw.fits"
arr_chw = (rng.random((3, 25, 20)) * 65535).astype(np.uint16)
fits.PrimaryHDU(arr_chw).writeto(fits_chw)
d2, _ = ImageLoader.load_image(str(fits_chw), preserve_color=True)
check("loader: FITS (3,H,W) als RGB interpretiert", d2.shape == (25, 20, 3),
      f"shape={d2.shape}")
check("loader: FITS (3,H,W) Werte korrekt",
      np.allclose(d2, np.transpose(arr_chw, (1, 2, 0)).astype(np.float32) / 65535.0, atol=1e-6))
d3, _ = ImageLoader.load_image(str(fits_chw))
check("loader: FITS Default bleibt 2D", d3.ndim == 2, f"shape={d3.shape}")

# =====================================================================
n_pass = sum(1 for _, ok in RESULTS if ok)
n_total = len(RESULTS)
print()
print(f"==== {n_pass}/{n_total} Tests bestanden ====")
if n_pass < n_total:
    print("FEHLGESLAGEN:")
    for name, ok in RESULTS:
        if not ok:
            print(f"  - {name}")
sys.exit(0 if n_pass == n_total else 1)
