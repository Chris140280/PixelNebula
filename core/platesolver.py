"""
Plate Solving mit Positions-Hinweis gegen einen lokalen Gaia-Katalog.

Ablauf:
  1. Sterndetektion im Bild (DAOStarFinder via AstroTools)
  2. Kegelabfrage im lokalen Katalog um den Positions-Hinweis
  3. Gnomonische Projektion der Katalogsterne in die Tangentialebene
  4. RANSAC-Aehnlichkeitstransformation (Bildpixel -> Tangentialebene,
     optional mit Spiegelung fuer gespiegelte Optik)
  5. WCS-Fit (TAN-Projektion, optional SIP) via astropy

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from core.astro_tools import AstroTools

try:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.wcs.utils import fit_wcs_from_points, proj_plane_pixel_scales
    ASTROPY_WCS_AVAILABLE = True
except ImportError:
    ASTROPY_WCS_AVAILABLE = False

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


@dataclass
class SolveResult:
    """Ergebnis einer Plate-Solving-Loesung."""
    success: bool
    message: str
    wcs: Optional[Any] = None
    center_ra: float = float("nan")
    center_dec: float = float("nan")
    scale_arcsec_px: float = float("nan")
    rotation_deg: float = float("nan")
    rms_arcsec: float = float("nan")
    n_stars: int = 0
    n_matched: int = 0
    n_catalog: int = 0

    def summary(self) -> str:
        if not self.success:
            return f"Fehlgeschlagen: {self.message}"
        return (
            f"Zentrum: RA {self.center_ra:.5f}°   Dec {self.center_dec:+.5f}°\n"
            f"Bildmaßstab: {self.scale_arcsec_px:.3f} \"/px\n"
            f"Rotation (PA der Oben-Richtung): {self.rotation_deg:.2f}°\n"
            f"RMS-Residuum: {self.rms_arcsec:.2f} \"\n"
            f"Zugeordnete Sterne: {self.n_matched} von {self.n_stars} detektierten\n"
            f"Katalogsterne im Suchfeld: {self.n_catalog}"
        )


def tangent_plane(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """
    Gnomonische Projektion nach (xi, eta) in arcsec um (ra0, dec0).
    xi zeigt nach Osten, eta nach Norden.
    """
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    ra0 = math.radians(float(ra0_deg))
    dec0 = math.radians(float(dec0_deg))
    dra = ra - ra0
    cosc = (np.sin(dec0) * np.sin(dec)
            + np.cos(dec0) * np.cos(dec) * np.cos(dra))
    cosc = np.clip(cosc, 1e-12, None)
    xi = np.cos(dec) * np.sin(dra) / cosc
    eta = (np.cos(dec0) * np.sin(dec)
           - np.sin(dec0) * np.cos(dec) * np.cos(dra)) / cosc
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


# ==================== AEHNLICHKEITSTRANSFORMATIONEN ====================
# Komplexe Arithmetik: Punkt (x, y) -> z = x + i*y.
# Normale Abbildung:  q = a * z + t
# Gespiegelt:         q = a * conj(z) + t


def _similarity_from_two(p1, p2, q1, q2, reflect=False):
    """Aehnlichkeitstransformation aus zwei Korrespondenzen."""
    vp = complex(p2[0] - p1[0], p2[1] - p1[1])
    vq = complex(q2[0] - q1[0], q2[1] - q1[1])
    if abs(vp) < 1e-9 or abs(vq) < 1e-9:
        return None
    z1 = complex(p1[0], p1[1])
    q1c = complex(q1[0], q1[1])
    if reflect:
        a = vq / vp.conjugate()
        t = q1c - a * z1.conjugate()
    else:
        a = vq / vp
        t = q1c - a * z1
    return a, t


def _apply_similarity(points, a, t, reflect=False):
    z = points[:, 0] + 1j * points[:, 1]
    if reflect:
        z = z.conjugate()
    w = a * z + t
    return np.column_stack((w.real, w.imag))


def _fit_similarity(p, q, reflect=False):
    """Least-Squares-Aehnlichkeit p -> q (Procrustes)."""
    cp = p.mean(axis=0)
    cq = q.mean(axis=0)
    zp = (p[:, 0] - cp[0]) + 1j * (p[:, 1] - cp[1])
    zq = (q[:, 0] - cq[0]) + 1j * (q[:, 1] - cq[1])
    if reflect:
        zp = zp.conjugate()
    denom = float(np.sum(np.abs(zp) ** 2))
    if denom < 1e-12:
        return None
    a = np.sum(zq * zp.conjugate()) / denom
    cp_c = complex(cp[0], cp[1])
    cq_c = complex(cq[0], cq[1])
    if reflect:
        t = cq_c - a * cp_c.conjugate()
    else:
        t = cq_c - a * cp_c
    return a, t


# ==================== HAUPTFUNKTION ====================

def solve(image: np.ndarray, catalog,
          ra_hint: float, dec_hint: float,
          scale_hint_arcsec_px: float,
          rotation_hint_deg: float = 0.0,
          epoch: Optional[float] = None,
          search_radius_px: Optional[float] = None,
          inlier_threshold_px: float = 4.0,
          max_stars: int = 250,
          ransac_iterations: int = 400,
          min_matches: int = 8,
          sip_degree: Optional[int] = 2,
          detection_fwhm: float = 3.0,
          detection_sigma: float = 4.0,
          progress_cb: Optional[Callable[[float, str], None]] = None,
          seed: int = 42) -> SolveResult:
    """
    Plate Solving mit Positions-Hinweis.

    Args:
        image: Bild (2D oder RGB), beliebige Skala
        catalog: GaiaCatalog-Instanz (lokaler Katalog)
        ra_hint, dec_hint: grobe Zentrumkoordinaten (ICRS, Grad)
        scale_hint_arcsec_px: grober Bildmaßstab in arcsec/px
        rotation_hint_deg: grobe Positionswinkel der Bild-Oben-Richtung
                           (Grad, ostwaerts von Nord; 0 = Norden oben)
        epoch: Beobachtungs-epoche (Jahr) fuer Eigenbewegungs-Propagation
        search_radius_px: Suchradius fuer Kandidatenpaare in px
                          (None = automatisch: max(30, 8% der Bildkante))
        inlier_threshold_px: Inlier-Schwelle in px
        max_stars: maximale Zahl detektierter Sterne (hellste)
        ransac_iterations: RANSAC-Iterationen pro Orientierung
        min_matches: minimale Zahl zugeordneter Sterne
        sip_degree: SIP-Verzeichnungsgrad fuer den WCS-Fit (None = aus)
        detection_fwhm, detection_sigma: Parameter der Sterndetektion
        progress_cb: callback(fortschritt 0..1, meldung)
        seed: Zufallsseed fuer RANSAC (reproduzierbar)

    Returns:
        SolveResult mit WCS und Statistiken
    """
    def progress(frac: float, msg: str):
        if progress_cb:
            progress_cb(frac, msg)

    if not ASTROPY_WCS_AVAILABLE:
        return SolveResult(False, "astropy (WCS) ist nicht verfuegbar.")
    if not SCIPY_AVAILABLE:
        return SolveResult(False, "scipy (cKDTree) ist nicht verfuegbar.")

    img = np.asarray(image, dtype=np.float32)
    gray = AstroTools._to_gray(img)
    gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = gray.shape

    s = float(scale_hint_arcsec_px)
    if s <= 0:
        return SolveResult(False, "Bildmaßstab muss > 0 sein.")
    min_matches = int(min_matches)

    # ---- 1. Sterndetektion ----
    progress(0.05, "Sterne werden detektiert ...")
    stars = AstroTools.detect_stars(gray, fwhm=float(detection_fwhm),
                                    threshold_sigma=float(detection_sigma),
                                    max_stars=int(max_stars))
    xs = np.asarray(stars["x"], dtype=np.float64)
    ys = np.asarray(stars["y"], dtype=np.float64)
    n_stars = int(xs.size)
    if n_stars < min_matches:
        return SolveResult(
            False, f"Nur {n_stars} Sterne detektiert "
                   f"(mindestens {min_matches} benoetigt).",
            n_stars=n_stars)
    pix = np.column_stack((xs, ys))

    # ---- 2. Katalog-Kegelabfrage ----
    fov_diag_deg = math.hypot(w, h) * s / 3600.0
    radius_deg = 0.5 * fov_diag_deg * 1.5 + 0.2
    progress(0.15, f"Katalogabfrage (Radius {radius_deg:.2f}°) ...")
    cat = catalog.cone_query(float(ra_hint), float(dec_hint), radius_deg,
                             epoch=epoch)
    n_cat = int(cat["ra"].size)
    if n_cat < min_matches:
        return SolveResult(
            False, f"Nur {n_cat} Katalogsterne im Suchfeld — Position, "
                   f"Maßstab oder Katalogabdeckung pruefen.",
            n_stars=n_stars, n_catalog=n_cat)

    # ---- 3. Tangentialebene + KD-Baum ----
    xi, eta = tangent_plane(cat["ra"], cat["dec"],
                            float(ra_hint), float(dec_hint))
    cat_plane = np.column_stack((xi, eta))
    tree = cKDTree(cat_plane)

    # ---- 4. Initiale Schaetzung Pixel -> Ebene aus dem Hinweis ----
    # a0 = -s * exp(-i*PA): Norden oben (PA=0) => Bild-rechts = Westen
    pa = math.radians(float(rotation_hint_deg))
    a0 = -s * complex(math.cos(pa), -math.sin(pa))
    c = complex((w - 1) / 2.0, (h - 1) / 2.0)
    t0 = -a0 * c
    guess = _apply_similarity(pix, a0, t0)

    if search_radius_px is None:
        search_radius_px = max(30.0, 0.08 * max(w, h))
    search_arcsec = float(search_radius_px) * s
    inlier_arcsec = max(float(inlier_threshold_px) * s, 1e-6)

    progress(0.25, "Kandidatenpaare werden gesucht ...")
    neighbor_lists = tree.query_ball_point(guess, r=search_arcsec)
    pair_list = []
    for i, nb in enumerate(neighbor_lists):
        if len(nb) > 6:
            d = np.linalg.norm(cat_plane[nb] - guess[i], axis=1)
            nb = [nb[j] for j in np.argsort(d)[:6]]
        for j in nb:
            pair_list.append((i, int(j)))
    if len(pair_list) < min_matches:
        return SolveResult(
            False, "Keine Kandidatenpaare im Suchradius — Suchradius "
                   "vergroessern oder Positions-Hinweis pruefen.",
            n_stars=n_stars, n_catalog=n_cat)
    pairs = np.asarray(pair_list, dtype=np.int64)

    # ---- 5. RANSAC ----
    progress(0.35, "RANSAC-Abgleich ...")
    rng = np.random.default_rng(seed)
    n_pairs = len(pairs)

    def count_inliers(a, t, reflect):
        pred = _apply_similarity(pix, a, t, reflect)
        d, _ = tree.query(pred, k=1, distance_upper_bound=inlier_arcsec)
        return int(np.sum(np.isfinite(d)))

    best = None  # (n_inliers, a, t, reflect)
    for reflect in (False, True):
        for _ in range(int(ransac_iterations)):
            i1, i2 = rng.integers(0, n_pairs, size=2)
            if i1 == i2:
                continue
            s1, c1 = pairs[i1]
            s2, c2 = pairs[i2]
            if s1 == s2 or c1 == c2:
                continue
            sim = _similarity_from_two(pix[s1], pix[s2],
                                       cat_plane[c1], cat_plane[c2],
                                       reflect=reflect)
            if sim is None:
                continue
            a, t = sim
            scale = abs(a)
            if not (0.2 * s < scale < 5.0 * s):
                continue
            n_in = count_inliers(a, t, reflect)
            if best is None or n_in > best[0]:
                best = (n_in, a, t, reflect)

    if best is None or best[0] < min_matches:
        n_best = best[0] if best else 0
        return SolveResult(
            False, f"RANSAC fand nur {n_best} Uebereinstimmungen "
                   f"(mind. {min_matches} noetig) — Hinweis zu grob? "
                   f"Suchradius vergroessern?",
            n_stars=n_stars, n_catalog=n_cat)

    _, a, t, reflect = best

    # ---- 6. Verfeinerung: LSQ-Refit + engeres Matching ----
    progress(0.6, "Verfeinerung ...")
    match_star_idx = None
    match_cat_idx = None
    for _ in range(2):
        pred = _apply_similarity(pix, a, t, reflect)
        d, j = tree.query(pred, k=1, distance_upper_bound=inlier_arcsec)
        ok = np.isfinite(d)
        if int(np.sum(ok)) < min_matches:
            break
        star_idx = np.nonzero(ok)[0]
        cat_idx = np.asarray(j[ok], dtype=np.int64)
        d_ok = d[ok]
        # Duplikate (gleicher Katalogstern) aufloesen: naechsten behalten
        order = np.argsort(d_ok, kind="stable")
        star_idx = star_idx[order]
        cat_idx = cat_idx[order]
        _, first = np.unique(cat_idx, return_index=True)
        star_idx = star_idx[first]
        cat_idx = cat_idx[first]
        if star_idx.size < min_matches:
            break
        sim = _fit_similarity(pix[star_idx], cat_plane[cat_idx],
                              reflect=reflect)
        if sim is None:
            break
        a, t = sim
        match_star_idx = star_idx
        match_cat_idx = cat_idx

    if match_star_idx is None or match_star_idx.size < min_matches:
        return SolveResult(
            False, "Verfeinerung fehlgeschlagen (zu wenige Matches).",
            n_stars=n_stars, n_catalog=n_cat)

    # Plausibilitaet: ein echter Solve ordnet einen nennenswerten Anteil
    # der detektierten Sterne zu; Scheinloesungen bleiben deutlich darunter.
    n_matched = int(match_star_idx.size)
    min_effective = max(min_matches, int(math.ceil(0.1 * n_stars)))
    if n_matched < min_effective:
        return SolveResult(
            False, f"Nur {n_matched} von {n_stars} detektierten Sternen "
                   f"zugeordnet — Positions-Hinweis, Maßstab oder "
                   f"Suchradius pruefen.",
            n_stars=n_stars, n_catalog=n_cat, n_matched=n_matched)

    # ---- 7. WCS-Fit ----
    # fit_wcs_from_points erwartet (x, y) als Tupel von Arrays in
    # 0-basierter Pixelkonvention (wie die High-Level-WCS-API; in
    # astropy 8 verifiziert per Round-Trip) und ein SkyCoord-Objekt.
    # Die zurueckgegebene WCS ist Standard-FITS-konform (CRPIX 1-basiert)
    # und damit direkt fuer den FITS-Export geeignet.
    progress(0.8, "WCS wird gefittet ...")
    sky = np.column_stack((cat["ra"][match_cat_idx],
                           cat["dec"][match_cat_idx]))
    xy = pix[match_star_idx]
    sky_coord = SkyCoord(ra=sky[:, 0] * u.deg, dec=sky[:, 1] * u.deg,
                         frame="icrs")
    xy_input = (xy[:, 0], xy[:, 1])
    wcs = None
    try:
        wcs = fit_wcs_from_points(xy_input, sky_coord, projection="TAN",
                                  sip_degree=int(sip_degree) if sip_degree else None)
    except Exception:
        wcs = None
    if wcs is None and sip_degree:
        try:
            wcs = fit_wcs_from_points(xy_input, sky_coord, projection="TAN",
                                      sip_degree=None)
        except Exception as e:
            return SolveResult(
                False, f"WCS-Fit fehlgeschlagen: {e}",
                n_stars=n_stars, n_catalog=n_cat,
                n_matched=int(match_star_idx.size))
    if wcs is None:
        return SolveResult(
            False, "WCS-Fit fehlgeschlagen.",
            n_stars=n_stars, n_catalog=n_cat,
            n_matched=int(match_star_idx.size))

    # ---- 8. Statistiken (High-Level-API ist 0-basiert) ----
    progress(0.95, "Statistik ...")
    cx0, cy0 = (w - 1) / 2.0, (h - 1) / 2.0
    center_world = wcs.pixel_to_world(cx0, cy0)
    center_ra = float(center_world.ra.deg)
    center_dec = float(center_world.dec.deg)

    scales = proj_plane_pixel_scales(wcs)  # deg/px
    scale_arcsec = float(np.mean(np.abs(scales)) * 3600.0)

    # Rotation: PA der Bild-Oben-Richtung (y-) am Zentrum
    p0 = wcs.pixel_to_world(cx0, cy0)
    p1 = wcs.pixel_to_world(cx0, cy0 - 100.0)
    xi0, eta0 = tangent_plane([p0.ra.deg], [p0.dec.deg],
                              p0.ra.deg, p0.dec.deg)
    xi1, eta1 = tangent_plane([p1.ra.deg], [p1.dec.deg],
                              p0.ra.deg, p0.dec.deg)
    rot = math.degrees(math.atan2(float(xi1[0] - xi0[0]),
                                  float(eta1[0] - eta0[0]))) % 360.0

    # RMS der Residuen in arcsec
    px_pred, py_pred = wcs.world_to_pixel_values(sky[:, 0], sky[:, 1])
    pred_pix = np.column_stack((px_pred, py_pred))
    resid = np.linalg.norm(pred_pix - xy, axis=1) * scale_arcsec
    rms = float(np.sqrt(np.mean(resid ** 2)))

    progress(1.0, "Fertig.")
    return SolveResult(
        success=True,
        message="Gelöst.",
        wcs=wcs,
        center_ra=center_ra,
        center_dec=center_dec,
        scale_arcsec_px=scale_arcsec,
        rotation_deg=rot,
        rms_arcsec=rms,
        n_stars=n_stars,
        n_matched=int(match_star_idx.size),
        n_catalog=n_cat,
    )
