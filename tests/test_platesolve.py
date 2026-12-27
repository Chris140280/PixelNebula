"""
Test: Lokaler Gaia-Katalog (core/catalog.py) und Plate Solver
(core/platesolver.py) — headless, mit synthetischen Daten.

Ausfuehrung:
    py tests/test_platesolve.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import math
import tempfile
from pathlib import Path

import numpy as np

from core.catalog import GaiaCatalog, GAIA_EPOCH
from core.platesolver import (solve, tangent_plane, _similarity_from_two,
                              _apply_similarity, _fit_similarity, SolveResult)
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
    if not cond:
        FAILURES.append(name)


rng = np.random.default_rng(2024)
TMP = Path(tempfile.mkdtemp(prefix="pn_platesolve_"))

print("=== 1. Katalog Speichern/Laden + Kegelabfrage ===")
# Synthetischer All-Sky-Katalog: 60000 Sterne gleichverteilt auf der Kugel
N = 60000
u = rng.random(N)
v = rng.random(N)
dec_all = np.degrees(np.arcsin(2 * u - 1))
ra_all = 360.0 * v
mag_all = rng.uniform(8, 18, N).astype(np.float32)
pmra_all = rng.normal(0, 5, N).astype(np.float32)
pmdec_all = rng.normal(0, 5, N).astype(np.float32)

cat_path = str(TMP / "test_catalog.npz")
GaiaCatalog.save(cat_path, ra_all, dec_all, mag_all, pmra_all, pmdec_all,
                 meta={"mag_limit": 18.0, "region": "synthetic"},
                 bin_size_deg=1.0)
cat = GaiaCatalog(cat_path)
check("Katalog geladen", len(cat) == N, f"({len(cat)})")
check("Meta erhalten", cat.meta.get("mag_limit") == 18.0)

# Kegelabfrage vs. Brute-Force
ra0, dec0, rad = 123.4, -23.5, 2.0
res = cat.cone_query(ra0, dec0, rad)
# Brute force
d_ra = np.radians(ra_all - ra0)
d_dec = np.radians(dec_all)
d_dec0 = math.radians(dec0)
cosd = (np.sin(d_dec) * math.sin(d_dec0)
        + np.cos(d_dec) * math.cos(d_dec0) * np.cos(d_ra))
bf = np.degrees(np.arccos(np.clip(cosd, -1, 1))) <= rad
check("Kegelabfrage: Anzahl == Brute-Force", res["ra"].size == int(bf.sum()),
      f"({res['ra'].size} vs {int(bf.sum())})")
check("Kegelabfrage: alle innerhalb Radius",
      bool(np.all(np.degrees(np.arccos(np.clip(
          np.sin(np.radians(res["dec"])) * math.sin(d_dec0)
          + np.cos(np.radians(res["dec"])) * math.cos(d_dec0)
          * np.cos(np.radians(res["ra"]) - math.radians(ra0)), -1, 1)))) <= rad + 1e-9))

# Pol-Nähe und RA-Wrap
res_pole = cat.cone_query(10.0, 89.0, 3.0)
bf_pole = (np.abs(dec_all) > 86.0)
check("Kegelabfrage Pol-Region liefert Sterne", res_pole["ra"].size > 0,
      f"({res_pole['ra'].size})")
res_wrap = cat.cone_query(359.5, 0.0, 2.0)
d_ra_w = np.radians(((ra_all - 359.5 + 180) % 360) - 180)
cosd_w = np.sin(np.radians(dec_all)) * 0.0 + np.cos(np.radians(dec_all)) * np.cos(d_ra_w)
bf_wrap = np.degrees(np.arccos(np.clip(cosd_w, -1, 1))) <= 2.0
check("Kegelabfrage RA-Wrap == Brute-Force",
      res_wrap["ra"].size == int(bf_wrap.sum()),
      f"({res_wrap['ra'].size} vs {int(bf_wrap.sum())})")

print("=== 2. Epochenpropagation ===")
# Einzelner Stern mit bekannter Eigenbewegung
ra_s, dec_s = 100.0, 20.0
pmra_s, pmdec_s = 100.0, -50.0  # mas/yr
p = str(TMP / "pm_test.npz")
GaiaCatalog.save(p, [ra_s], [dec_s], [12.0], [pmra_s], [pmdec_s])
c1 = GaiaCatalog(p)
epoch = GAIA_EPOCH + 10.0  # 10 Jahre spaeter
r = c1.cone_query(ra_s, dec_s, 1.0, epoch=epoch)
dt = 10.0
exp_dec = dec_s + pmdec_s * dt / 3.6e6
exp_ra = ra_s + (pmra_s * dt / 3.6e6) / math.cos(math.radians(dec_s))
check("Propagation Dec", abs(float(r["dec"][0]) - exp_dec) < 1e-9,
      f"({float(r['dec'][0]):.8f} vs {exp_dec:.8f})")
check("Propagation RA (cos(dec)-Korrektur)",
      abs(float(r["ra"][0]) - exp_ra) < 1e-9,
      f"({float(r['ra'][0]):.8f} vs {exp_ra:.8f})")
r0 = c1.cone_query(ra_s, dec_s, 1.0, epoch=None)
check("Ohne Epoche unveraendert", abs(float(r0["ra"][0]) - ra_s) < 1e-12)

print("=== 3. Aehnlichkeitstransformationen ===")
pts = rng.random((50, 2)) * 100
# bekannte Transformation: Scale 2.5, Rotation 30deg, Translation (7, -3)
th = math.radians(30.0)
a_true = 2.5 * complex(math.cos(th), math.sin(th))
t_true = complex(7.0, -3.0)
q = _apply_similarity(pts, a_true, t_true)
sim = _fit_similarity(pts, q)
check("LSQ-Fit rekonstruiert a", abs(sim[0] - a_true) < 1e-9,
      f"(|a|={abs(sim[0]):.6f} vs {abs(a_true):.6f})")
check("LSQ-Fit rekonstruiert t", abs(sim[1] - t_true) < 1e-9)
q2 = _apply_similarity(pts, sim[0], sim[1])
check("LSQ-Fit Anwendung rund", np.allclose(q2, q, atol=1e-9))

# Zwei-Punkte-Konstruktion
sim2 = _similarity_from_two(pts[0], pts[1], q[0], q[1])
check("2-Punkte-Similarity korrekt",
      sim2 is not None and abs(sim2[0] - a_true) < 1e-9
      and abs(sim2[1] - t_true) < 1e-9)

# Spiegelung
q_refl = _apply_similarity(pts, a_true, t_true, reflect=True)
sim_r = _fit_similarity(pts, q_refl, reflect=True)
check("Spiegelungs-Fit rekonstruiert",
      abs(sim_r[0] - a_true) < 1e-9 and abs(sim_r[1] - t_true) < 1e-9)
q_refl2 = _apply_similarity(pts, sim_r[0], sim_r[1], reflect=True)
check("Spiegelungs-Anwendung rund", np.allclose(q_refl2, q_refl, atol=1e-9))

print("=== 4. Tangentialebene ===")
xi, eta = tangent_plane([ra0], [dec0], ra0, dec0)
check("Zentrum projiziert auf Ursprung",
      abs(float(xi[0])) < 1e-9 and abs(float(eta[0])) < 1e-9)
# 1 Grad nach Osten am Aequator -> xi ~ 3600 arcsec
xi_e, eta_e = tangent_plane([1.0], [0.0], 0.0, 0.0)
check("Osten = +xi", float(xi_e[0]) > 3500 and abs(float(eta_e[0])) < 1.0,
      f"(xi={float(xi_e[0]):.1f}\")")
xi_n, eta_n = tangent_plane([0.0], [1.0], 0.0, 0.0)
check("Norden = +eta", float(eta_n[0]) > 3500 and abs(float(xi_n[0])) < 1.0,
      f"(eta={float(eta_n[0]):.1f}\")")

print("=== 5. WCS-Pixelkonvention (fit_wcs_from_points) ===")
W, H = 800, 600
ra_c, dec_c = 56.75, 24.12
scale_arcsec = 2.0
scale_deg = scale_arcsec / 3600.0


def make_truth_wcs(pa_deg=0.0):
    w = WCS(naxis=2)
    w.wcs.crpix = [W / 2.0 + 0.5, H / 2.0 + 0.5]  # 1-basiert (FITS)
    w.wcs.crval = [ra_c, dec_c]
    # Standard-Orientierung (Norden oben, Osten links, numpy-Zeilen
    # nach unten = Süden): beide cdelt negativ, Determinante positiv
    w.wcs.cdelt = [-scale_deg, -scale_deg]
    th = math.radians(pa_deg)
    w.wcs.pc = [[math.cos(th), -math.sin(th)],
                [math.sin(th), math.cos(th)]]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


truth = make_truth_wcs(0.0)
# Zentrum muss auf crval abbilden (0-basiert: (W-1)/2 == FITS W/2+0.5)
c_world = truth.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0)
check("Truth-WCS Zentrum == crval",
      abs(c_world.ra.deg - ra_c) < 1e-9 and abs(c_world.dec.deg - dec_c) < 1e-9)
# Pixelkonvention: Paare aus Truth-WCS fitten (0-basiert + SkyCoord,
# in astropy 8 verifiziert) und zurueckprojizieren (High-Level 0-basiert)
from astropy.coordinates import SkyCoord
import astropy.units as u
sky_ra = ra_c + rng.uniform(-0.1, 0.1, 40) / max(math.cos(math.radians(dec_c)), 0.2)
sky_dec = dec_c + rng.uniform(-0.08, 0.08, 40)
px, py = truth.world_to_pixel_values(sky_ra, sky_dec)
xy = np.column_stack((px, py))
sky = np.column_stack((sky_ra, sky_dec))
sky_coord = SkyCoord(ra=sky_ra * u.deg, dec=sky_dec * u.deg, frame="icrs")
fitted = fit_wcs_from_points((px, py), sky_coord,
                             projection="TAN", sip_degree=None)
fx, fy = fitted.world_to_pixel_values(sky_ra, sky_dec)
resid = np.max(np.hypot(fx - px, fy - py))
check("fit_wcs_from_points Pixelkonvention konsistent (<0.05 px)",
      resid < 0.05, f"(max Residuum {resid:.4f} px)")

print("=== 6. Solver End-to-End (synthetisches Bild) ===")


def make_synthetic_field(n_stars=3000, half_size_deg=0.6, seed=7):
    """Katalog + Wahres WCS + gerendertes Bild um (ra_c, dec_c)."""
    r = np.random.default_rng(seed)
    n = n_stars
    dra = r.uniform(-half_size_deg, half_size_deg, n) / math.cos(math.radians(dec_c))
    ddec = r.uniform(-half_size_deg, half_size_deg, n)
    ra = ra_c + dra
    dec = dec_c + ddec
    mag = r.uniform(10.0, 17.0, n)
    return ra, dec, mag


def render_image(wcs_obj, ra, dec, mag, shape=(H, W), sigma=1.5, seed=99):
    r = np.random.default_rng(seed)
    h, w = shape
    img = np.full(shape, 0.05, dtype=np.float32)
    px, py = wcs_obj.world_to_pixel_values(ra, dec)
    amp = 0.5 * np.power(10.0, -0.4 * (mag - 12.0))
    amp = np.clip(amp, 0.02, 0.95)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    count = 0
    for x, y, a in zip(px, py, amp):
        if not (8 <= x < w - 8 and 8 <= y < h - 8):
            continue
        img += (a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2)
                           / (2 * sigma ** 2))).astype(np.float32)
        count += 1
    img += r.normal(0, 0.008, shape).astype(np.float32)
    return np.clip(img, 0, None).astype(np.float32), count


ra_f, dec_f, mag_f = make_synthetic_field()
cat_path2 = str(TMP / "field_catalog.npz")
GaiaCatalog.save(cat_path2, ra_f, dec_f, mag_f.astype(np.float32),
                 bin_size_deg=0.5)
field_cat = GaiaCatalog(cat_path2)

truth0 = make_truth_wcs(0.0)
img, n_rendered = render_image(truth0, ra_f, dec_f, mag_f)
check("Bild gerendert", n_rendered > 100, f"({n_rendered} Sterne im Bild)")

# Hint gestoert: Zentrum 0.02 deg daneben, Scale 5% daneben, Rotation 3 deg
res = solve(img, field_cat,
            ra_hint=ra_c + 0.02 / math.cos(math.radians(dec_c)),
            dec_hint=dec_c - 0.015,
            scale_hint_arcsec_px=scale_arcsec * 1.05,
            rotation_hint_deg=3.0,
            search_radius_px=120.0,
            detection_fwhm=3.5,
            min_matches=10)
check("Solver erfolgreich", res.success, f"({res.message})")
if res.success:
    d_ra = abs(res.center_ra - ra_c) * math.cos(math.radians(dec_c)) * 3600
    d_dec = abs(res.center_dec - dec_c) * 3600
    check("Zentrum genau (<20\")", max(d_ra, d_dec) < 20.0,
          f"(dRA={d_ra:.2f}\", dDec={d_dec:.2f}\")")
    check("Maßstab genau (<1%)",
          abs(res.scale_arcsec_px - scale_arcsec) / scale_arcsec < 0.01,
          f"({res.scale_arcsec_px:.4f} vs {scale_arcsec})")
    # Wahrheit-PA aus Truth-WCS auf dieselbe Weise wie der Solver berechnen
    p0 = truth0.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0)
    p1 = truth0.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0 - 100.0)
    xi0, eta0 = tangent_plane([p0.ra.deg], [p0.dec.deg], p0.ra.deg, p0.dec.deg)
    xi1, eta1 = tangent_plane([p1.ra.deg], [p1.dec.deg], p0.ra.deg, p0.dec.deg)
    pa_true = math.degrees(math.atan2(float(xi1[0] - xi0[0]),
                                      float(eta1[0] - eta0[0]))) % 360.0
    d_pa = abs((res.rotation_deg - pa_true + 180) % 360 - 180)
    check("Rotation genau (<1deg)", d_pa < 1.0,
          f"({res.rotation_deg:.3f} vs {pa_true:.3f})")
    check("RMS klein (<2\")", res.rms_arcsec < 2.0,
          f"({res.rms_arcsec:.3f}\")")
    check("Genug Matches", res.n_matched >= 50,
          f"({res.n_matched}/{res.n_stars})")

print("=== 7. Solver mit rotiertem Truth-WCS ===")
truth_rot = make_truth_wcs(35.0)
img_rot, n_r = render_image(truth_rot, ra_f, dec_f, mag_f, seed=123)


# Wahrheit-PA aus Truth-WCS auf dieselbe Weise wie der Solver berechnen
def truth_pa(wcs_obj):
    p0 = wcs_obj.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0)
    p1 = wcs_obj.pixel_to_world((W - 1) / 2.0, (H - 1) / 2.0 - 100.0)
    xi0, eta0 = tangent_plane([p0.ra.deg], [p0.dec.deg], p0.ra.deg, p0.dec.deg)
    xi1, eta1 = tangent_plane([p1.ra.deg], [p1.dec.deg], p0.ra.deg, p0.dec.deg)
    return math.degrees(math.atan2(float(xi1[0] - xi0[0]),
                                   float(eta1[0] - eta0[0]))) % 360.0


pa_true_rot = truth_pa(truth_rot)
res_rot = solve(img_rot, field_cat,
                ra_hint=ra_c, dec_hint=dec_c,
                scale_hint_arcsec_px=scale_arcsec,
                rotation_hint_deg=pa_true_rot + 3.0,  # leicht gestoert
                search_radius_px=120.0,
                detection_fwhm=3.5,
                min_matches=10)
check("Rotierter Solver erfolgreich", res_rot.success, f"({res_rot.message})")
if res_rot.success:
    d_pa = abs((res_rot.rotation_deg - pa_true_rot + 180) % 360 - 180)
    check("Rotation rekonstruiert (<1deg)", d_pa < 1.0,
          f"({res_rot.rotation_deg:.3f} vs {pa_true_rot:.3f})")
    d_ra = abs(res_rot.center_ra - ra_c) * math.cos(math.radians(dec_c)) * 3600
    d_dec = abs(res_rot.center_dec - dec_c) * 3600
    check("Zentrum bei Rotation genau (<20\")", max(d_ra, d_dec) < 20.0,
          f"(dRA={d_ra:.2f}\", dDec={d_dec:.2f}\")")
    check("RMS bei Rotation klein (<2\")", res_rot.rms_arcsec < 2.0,
          f"({res_rot.rms_arcsec:.3f}\")")

print("=== 8. Gespiegeltes Bild ===")
img_mirror = np.fliplr(img).copy()
res_m = solve(img_mirror, field_cat,
              ra_hint=ra_c, dec_hint=dec_c,
              scale_hint_arcsec_px=scale_arcsec,
              rotation_hint_deg=0.0,
              search_radius_px=120.0,
              detection_fwhm=3.5,
              min_matches=10)
check("Gespiegeltes Bild loesbar (Reflexions-Zweig)", res_m.success,
      f"({res_m.message})")

print("=== 9. Fehlerfaelle ===")
res_far = solve(img, field_cat,
                ra_hint=ra_c + 10.0, dec_hint=dec_c + 10.0,
                scale_hint_arcsec_px=scale_arcsec,
                search_radius_px=120.0,
                detection_fwhm=3.5)
check("Falscher Hinweis -> sauberer Fehlschlag",
      (not res_far.success) and len(res_far.message) > 0,
      f"({res_far.message[:60]})")

blank = np.full((H, W), 0.05, dtype=np.float32)
res_blank = solve(blank, field_cat, ra_hint=ra_c, dec_hint=dec_c,
                  scale_hint_arcsec_px=scale_arcsec)
check("Leeres Bild -> sauberer Fehlschlag",
      (not res_blank.success) and "Sterne" in res_blank.message,
      f"({res_blank.message[:60]})")

print("=== 10. Summary-Text ===")
if res.success:
    s = res.summary()
    check("Summary enthaelt Zentrum/Maßstab/RMS",
          "Zentrum" in s and "Bildmaßstab" in s and "RMS" in s)

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
print("ERGEBNIS: ALLE PLATESOLVE-TESTS BESTANDEN")
print(f"Temp-Dateien: {TMP}")
