"""
Photometrische Farbkalibrierung (PCC) fuer PixelNebula.

Berechnet RGB-Verstaerkungen aus echten Sternfarben:

  1. Sterne im Bild detektieren (Luminanz, DAOStarFinder)
  2. ueber die WCS-Loesung (Plate Solving) zum lokalen Gaia-Katalog
     zuordnen (Kegelabfrage + Nearest-Neighbor in Pixelraum)
  3. Apertur-Photometrie pro Kanal an den zugeordneten Positionen
  4. robuste lineare Fits: instrumentelle Farbe (B-G, R-G) vs.
     Katalog-Farbe (BP-RP), mit Sigma-Clipping
  5. Gains so waehlen, dass ein Stern mit der Weissreferenz-Farbe
     (Default: Median BP-RP der zugeordneten Sterne) nach der
     Kalibrierung in allen drei Kanaelen gleich hell erscheint

Voraussetzung: Plate-Solve-Loesung (WCS) und ein Gaia-Katalog im
Format v2 mit BP-RP-Spalte (siehe core/catalog.py).

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


def _aperture_flux(channel: np.ndarray, x: float, y: float, r: int) -> float:
    """
    Einfacher Apertur-Fluss: Summe im Kreis (Radius r) minus lokaler
    Hintergrund (Median eines umgebenden Rings). NaN bei Randnähe.
    """
    h, w = channel.shape
    xi, yi = int(round(x)), int(round(y))
    r_out = r + 3
    if xi - r_out < 0 or yi - r_out < 0 or xi + r_out >= w or yi + r_out >= h:
        return float("nan")
    yy, xx = np.mgrid[yi - r_out:yi + r_out + 1, xi - r_out:xi + r_out + 1]
    dist2 = (xx - x) ** 2 + (yy - y) ** 2
    aperture = dist2 <= float(r) ** 2
    ring = (dist2 > (r + 1.5) ** 2) & (dist2 <= float(r_out) ** 2)
    stamp = channel[yi - r_out:yi + r_out + 1,
                    xi - r_out:xi + r_out + 1].astype(np.float64)
    bg = float(np.median(stamp[ring])) if ring.any() else 0.0
    return float((stamp[aperture] - bg).sum())


def _robust_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int, float]:
    """
    Robuster linearer Fit y = a*x + b mit iterativem Sigma-Clipping.
    Returns: (a, b, n_verwendet, rms).
    """
    keep = np.ones(len(x), dtype=bool)
    coef = (0.0, 0.0)
    for _ in range(4):
        if keep.sum() < 3:
            break
        A = np.vstack([x[keep], np.ones(int(keep.sum()))]).T
        coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        resid = y - (coef[0] * x + coef[1])
        med = float(np.median(resid[keep]))
        mad = float(np.median(np.abs(resid[keep] - med))) * 1.4826
        if mad <= 1e-12:
            break
        keep = np.abs(resid - med) <= 3.0 * mad
    if keep.sum() < 2:
        keep = np.ones(len(x), dtype=bool)
    A = np.vstack([x[keep], np.ones(int(keep.sum()))]).T
    coef, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
    resid = y[keep] - (coef[0] * x[keep] + coef[1])
    rms = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else float("nan")
    return float(coef[0]), float(coef[1]), int(keep.sum()), rms


def compute_pcc_gains(image: np.ndarray,
                      wcs,
                      catalog,
                      max_stars: int = 150,
                      fwhm: float = 3.0,
                      match_radius_px: float = 3.0,
                      aperture_radius: Optional[int] = None,
                      white_reference: Optional[float] = None,
                      progress_cb: Optional[Callable[[float, str], None]] = None
                      ) -> Dict[str, Any]:
    """
    Berechnet RGB-Verstaerkungen fuer die photometrische Farbkalibrierung.

    Args:
        image: RGB-Bild (float, HxWx3) — die Geometrie muss zur WCS passen
        wcs: astropy-WCS aus der Plate-Solve-Loesung
        catalog: GaiaCatalog (muss bp_rp-Spalte haben, Format v2)
        max_stars: Maximale Anzahl detektierter Sterne
        fwhm: Erwarteter Stern-FWHM in px (Detektion/Apertur)
        match_radius_px: Max. Zuordnungsdistanz Bild<->Katalog in px
        aperture_radius: Apertur-Radius in px (Default: 1.5 * fwhm)
        white_reference: BP-RP-Wert, der als "weiss" gelten soll
                         (Default: Median der zugeordneten Sterne)
        progress_cb: optionaler callback(fortschritt 0..1, meldung)

    Returns:
        Dict mit 'gains' (r, g, b), 'white_reference', 'n_detected',
        'n_matched', 'n_used', 'fit_bg', 'fit_rg' (je (a, b, rms))

    Raises:
        ValueError: bei fehlender BP/RP-Spalte, zu wenigen Sternen
                    oder fehlgeschlagener Zuordnung
    """
    from core.astro_tools import AstroTools

    def progress(frac: float, msg: str):
        if progress_cb:
            progress_cb(frac, msg)

    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("PCC benoetigt ein RGB-Bild (HxWx3).")
    if catalog is None or getattr(catalog, "bp_rp", None) is None:
        raise ValueError(
            "Der Katalog enthaelt keine BP/RP-Farbinformation.\n"
            "Bitte den Katalog mit der aktuellen PixelNebula-Version neu "
            "erstellen oder importieren (TAP-Download bzw. XML-Import "
            "mit phot_bp_mean_mag/phot_rp_mean_mag).")
    if wcs is None:
        raise ValueError("Keine WCS-Loesung vorhanden — bitte zuerst "
                         "ein Plate Solving durchfuehren.")

    h, w = img.shape[:2]

    # 1. Sterne detektieren
    progress(0.05, "Detektierte Sterne ...")
    gray = AstroTools._to_gray(img)
    stars = AstroTools.detect_stars(gray, fwhm=float(fwhm),
                                    max_stars=int(max_stars))
    xs, ys = stars['x'], stars['y']
    if len(xs) < 5:
        raise ValueError(f"Nur {len(xs)} Sterne detektiert — "
                         f"zu wenige fuer eine Farbkalibrierung.")

    # 2. Katalog-Kegel um das Bildzentrum + Zuordnung ueber WCS
    progress(0.25, "Katalogabfrage und Sternzuordnung ...")
    center_world = wcs.pixel_to_world(w / 2.0, h / 2.0)
    corner_world = wcs.pixel_to_world(0.0, 0.0)
    ra0 = float(center_world.ra.deg)
    dec0 = float(center_world.dec.deg)
    radius_deg = float(center_world.separation(corner_world).deg) * 1.05 + 0.01

    cat = catalog.cone_query(ra0, dec0, radius_deg)
    cat_bp_rp = cat.get("bp_rp")
    if cat_bp_rp is None or len(cat["ra"]) == 0:
        raise ValueError("Keine Katalogsterne im Bildfeld gefunden.")
    cat_x, cat_y = wcs.world_to_pixel_values(cat["ra"], cat["dec"])

    matched = []  # (bild_index, katalog_index)
    for i in range(len(xs)):
        d2 = (cat_x - float(xs[i])) ** 2 + (cat_y - float(ys[i])) ** 2
        j = int(np.argmin(d2))
        if float(d2[j]) <= float(match_radius_px) ** 2:
            matched.append((i, j))
    if len(matched) < 5:
        raise ValueError(
            f"Nur {len(matched)} Sterne zugeordnet — "
            f"WCS-Loesung und Katalog passen offenbar nicht zusammen.")

    # 3. Apertur-Photometrie pro Kanal
    progress(0.5, "Photometrie der zugeordneten Sterne ...")
    if aperture_radius is None:
        aperture_radius = max(2, int(round(float(fwhm) * 1.5)))
    r = int(aperture_radius)

    rows = []
    for i, j in matched:
        color = float(cat_bp_rp[j])
        if not np.isfinite(color):
            continue
        fluxes = []
        ok = True
        for c in range(3):
            f = _aperture_flux(img[..., c], float(xs[i]), float(ys[i]), r)
            if not np.isfinite(f) or f <= 0:
                ok = False
                break
            fluxes.append(f)
        if not ok:
            continue
        fr, fg, fb = fluxes
        rows.append((color,
                     -2.5 * math.log10(fb / fg),   # instrumentell B-G
                     -2.5 * math.log10(fr / fg)))  # instrumentell R-G
    if len(rows) < 5:
        raise ValueError("Zu wenige gueltige Photometrie-Messungen "
                         "fuer einen belastbaren Fit.")

    data = np.asarray(rows, dtype=np.float64)
    c_cat = data[:, 0]
    x_bg = data[:, 1]
    y_rg = data[:, 2]

    # 4. Robuste Fits instrumentelle Farbe vs. Katalogfarbe
    progress(0.75, "Robuste Farbanpassung (Sigma-Clipping) ...")
    a_bg, b_bg, n_bg, rms_bg = _robust_fit(c_cat, x_bg)
    a_rg, b_rg, n_rg, rms_rg = _robust_fit(c_cat, y_rg)

    # 5. Weissreferenz und Gains
    if white_reference is None:
        white_reference = float(np.median(c_cat))
    c_white = float(white_reference)

    # Nach Gain gilt: x' = x - 2.5*log10(gB/gG); Forderung x'(c_white) = 0
    g_b = 10.0 ** (0.4 * (a_bg * c_white + b_bg))
    g_r = 10.0 ** (0.4 * (a_rg * c_white + b_rg))
    g_g = 1.0
    # Auf mittleren Gain 1 normieren (Gesamthelligkeit bleibt erhalten)
    mean_g = (g_r + g_g + g_b) / 3.0
    if mean_g > 1e-12:
        g_r, g_g, g_b = g_r / mean_g, g_g / mean_g, g_b / mean_g
    # Sicherheits-Clamps gegen Ausreisser-Fits
    g_r = float(np.clip(g_r, 0.2, 5.0))
    g_g = float(np.clip(g_g, 0.2, 5.0))
    g_b = float(np.clip(g_b, 0.2, 5.0))

    progress(1.0, "Fertig.")
    return {
        "gains": (g_r, g_g, g_b),
        "white_reference": c_white,
        "n_detected": int(len(xs)),
        "n_matched": int(len(matched)),
        "n_used": int(len(rows)),
        "n_fit_bg": n_bg,
        "n_fit_rg": n_rg,
        "fit_bg": (a_bg, b_bg, rms_bg),
        "fit_rg": (a_rg, b_rg, rms_rg),
    }


def apply_gains(image: np.ndarray,
                gains: Tuple[float, float, float],
                mix: float = 1.0) -> np.ndarray:
    """
    Wendet RGB-Verstaerkungen auf ein Bild an (mit optionaler Zumischung).

    Args:
        image: RGB-Bild (HxWx3)
        gains: (r, g, b)-Verstaerkungen
        mix: 0..1 — 0 = Original, 1 = volle Wirkung

    Returns:
        Belegtes Bild (float32); Nicht-RGB-Bilder werden unveraendert
        zurueckgegeben.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    g = np.asarray(gains, dtype=np.float32).reshape(1, 1, 3)
    out = img * g
    mix = float(np.clip(mix, 0.0, 1.0))
    if mix < 1.0:
        out = img * (1.0 - mix) + out * mix
    return out.astype(np.float32)
