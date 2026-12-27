"""
Quality Module
Bildqualitäts-Bewertung für Astrofotografie (FWHM, Sterne, Eccentricity)

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict
from scipy import ndimage
from scipy.optimize import curve_fit
from dataclasses import dataclass, field

import warnings
warnings.filterwarnings('ignore')


@dataclass
class StarMeasurement:
    """Messung eines einzelnen Sterns"""
    x: float
    y: float
    fwhm: float  # Full Width at Half Maximum in Pixeln
    peak: float  # Peak-Intensität
    flux: float  # Gesamt-Fluss
    eccentricity: float  # 0 = perfekt rund, 1 = Linie
    theta: float  # Orientierung in Radiant


@dataclass
class ImageQuality:
    """Qualitätsbewertung eines Bildes"""
    filepath: str = ""
    star_count: int = 0
    median_fwhm: float = 0.0
    mean_fwhm: float = 0.0
    std_fwhm: float = 0.0
    median_eccentricity: float = 0.0
    mean_brightness: float = 0.0
    background_level: float = 0.0
    noise_level: float = 0.0
    snr_estimate: float = 0.0
    stars: List[StarMeasurement] = field(default_factory=list)

    @property
    def score(self) -> float:
        """
        Berechnet einen Qualitäts-Score (0-100)
        Höher = besser
        """
        if self.star_count == 0:
            return 0.0

        # FWHM Score (niedriger ist besser, typischer Bereich 2-10 Pixel)
        fwhm_score = max(0, 100 - (self.median_fwhm - 2) * 15)

        # Eccentricity Score (niedriger ist besser)
        ecc_score = max(0, 100 - self.median_eccentricity * 150)

        # Sterne Score (mehr ist besser, bis zu einem Punkt)
        star_score = min(100, self.star_count * 2)

        # SNR Score
        snr_score = min(100, self.snr_estimate * 10)

        # Gewichteter Durchschnitt
        total = (fwhm_score * 0.35 +
                 ecc_score * 0.25 +
                 star_score * 0.20 +
                 snr_score * 0.20)

        return min(100, max(0, total))

    def to_dict(self) -> dict:
        return {
            'filepath': self.filepath,
            'star_count': self.star_count,
            'median_fwhm': round(self.median_fwhm, 3),
            'mean_fwhm': round(self.mean_fwhm, 3),
            'median_eccentricity': round(self.median_eccentricity, 3),
            'mean_brightness': round(self.mean_brightness, 4),
            'background_level': round(self.background_level, 4),
            'noise_level': round(self.noise_level, 4),
            'snr_estimate': round(self.snr_estimate, 2),
            'score': round(self.score, 1),
        }


class QualityAnalyzer:
    """Analysiert die Qualität von Astro-Bildern"""

    def __init__(self,
                 detection_threshold: float = 0.1,
                 min_fwhm: float = 1.5,
                 max_fwhm: float = 20.0,
                 max_stars: int = 100):
        self.detection_threshold = detection_threshold
        self.min_fwhm = min_fwhm
        self.max_fwhm = max_fwhm
        self.max_stars = max_stars

    def analyze_image(self, image: np.ndarray, filepath: str = "") -> ImageQuality:
        """
        Analysiert ein einzelnes Bild

        Args:
            image: 2D Bild-Array
            filepath: Optional Dateipfad für Referenz

        Returns:
            ImageQuality Objekt mit allen Messungen
        """
        # Sicherstellen 2D und float
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)
        img = image.astype(np.float32)

        quality = ImageQuality(filepath=filepath)

        # Hintergrund und Rauschen schätzen
        quality.background_level = float(np.median(img))
        quality.noise_level = float(np.std(img - ndimage.median_filter(img, size=5)))
        quality.mean_brightness = float(np.mean(img))

        # Sterne erkennen
        stars = self._detect_and_measure_stars(img)
        quality.stars = stars
        quality.star_count = len(stars)

        if stars:
            fwhms = [s.fwhm for s in stars]
            eccs = [s.eccentricity for s in stars]

            quality.median_fwhm = float(np.median(fwhms))
            quality.mean_fwhm = float(np.mean(fwhms))
            quality.std_fwhm = float(np.std(fwhms))
            quality.median_eccentricity = float(np.median(eccs))

            # SNR Schätzung
            avg_peak = np.mean([s.peak for s in stars])
            if quality.noise_level > 1e-10:
                quality.snr_estimate = float(avg_peak / quality.noise_level)

        return quality

    def _detect_and_measure_stars(self, img: np.ndarray) -> List[StarMeasurement]:
        """Erkennt und vermisst Sterne im Bild"""
        # Normalisieren
        img_norm = img.copy()
        img_range = img_norm.max() - img_norm.min()
        if img_range > 1e-10:
            img_norm = (img_norm - img_norm.min()) / img_range

        # Hintergrund subtrahieren (großer Median-Filter)
        background = ndimage.median_filter(img_norm, size=20)
        img_sub = img_norm - background
        img_sub = np.clip(img_sub, 0, None)

        # Lokale Maxima finden
        max_filtered = ndimage.maximum_filter(img_sub, size=5)
        maxima = (img_sub == max_filtered) & (img_sub > self.detection_threshold)

        labeled, num = ndimage.label(maxima)
        coords = ndimage.center_of_mass(maxima, labeled, range(1, num + 1))

        if len(coords) == 0:
            return []

        # Nach Helligkeit sortieren
        brightness = [img_sub[int(c[0]), int(c[1])] for c in coords]
        sorted_indices = np.argsort(brightness)[::-1][:self.max_stars]

        stars = []
        for idx in sorted_indices:
            y, x = coords[idx]
            measurement = self._measure_star(img_sub, x, y)
            if measurement and self.min_fwhm <= measurement.fwhm <= self.max_fwhm:
                stars.append(measurement)

        return stars

    def _measure_star(self, img: np.ndarray, x: float, y: float,
                      box_size: int = 15) -> Optional[StarMeasurement]:
        """Vermisst einen einzelnen Stern mit 2D Gauss-Fit"""
        h, w = img.shape
        xi, yi = int(round(x)), int(round(y))

        # Boundary check
        half = box_size // 2
        if xi < half or xi >= w - half or yi < half or yi >= h - half:
            return None

        # Region extrahieren
        region = img[yi - half:yi + half + 1, xi - half:xi + half + 1].copy()

        if region.max() <= 0:
            return None

        # Koordinaten-Grid
        y_grid, x_grid = np.mgrid[0:region.shape[0], 0:region.shape[1]]

        # Initiale Parameter-Schätzung
        peak = region.max()
        cy, cx = np.unravel_index(region.argmax(), region.shape)

        # Moment-basierte Schätzung für Sigma
        total = region.sum()
        if total > 1e-10:
            x_mean = (x_grid * region).sum() / total
            y_mean = (y_grid * region).sum() / total
            x_var = ((x_grid - x_mean) ** 2 * region).sum() / total
            y_var = ((y_grid - y_mean) ** 2 * region).sum() / total
            sigma_x = np.sqrt(max(x_var, 0.5))
            sigma_y = np.sqrt(max(y_var, 0.5))
        else:
            x_mean, y_mean = cx, cy
            sigma_x = sigma_y = 2.0

        # 2D Gauss Funktion
        def gauss_2d(coords, amp, x0, y0, sx, sy, theta, offset):
            x, y = coords
            a = np.cos(theta) ** 2 / (2 * sx ** 2) + np.sin(theta) ** 2 / (2 * sy ** 2)
            b = np.sin(2 * theta) / (4 * sx ** 2) - np.sin(2 * theta) / (4 * sy ** 2)
            c = np.sin(theta) ** 2 / (2 * sx ** 2) + np.cos(theta) ** 2 / (2 * sy ** 2)
            return offset + amp * np.exp(-(a * (x - x0) ** 2 +
                                           2 * b * (x - x0) * (y - y0) +
                                           c * (y - y0) ** 2))

        try:
            p0 = [peak, x_mean, y_mean, sigma_x, sigma_y, 0, 0]
            coords = (x_grid.ravel(), y_grid.ravel())
            z = region.ravel()

            popt, _ = curve_fit(gauss_2d, coords, z, p0=p0, maxfev=2000)
            amp, x0, y0, sx, sy, theta, offset = popt

            # FWHM berechnen (2.355 * sigma)
            fwhm_x = 2.355 * abs(sx)
            fwhm_y = 2.355 * abs(sy)
            fwhm = (fwhm_x + fwhm_y) / 2.0

            # Eccentricity
            sx_abs, sy_abs = abs(sx), abs(sy)
            if max(sx_abs, sy_abs) > 1e-10:
                eccentricity = 1.0 - min(sx_abs, sy_abs) / max(sx_abs, sy_abs)
            else:
                eccentricity = 0.0

            # Flux (integrierte Intensität)
            flux = 2 * np.pi * abs(amp * sx * sy)

            return StarMeasurement(
                x=float(x0 + xi - half),
                y=float(y0 + yi - half),
                fwhm=float(fwhm),
                peak=float(amp),
                flux=float(flux),
                eccentricity=float(eccentricity),
                theta=float(theta),
            )

        except Exception:
            # Fallback: Moment-basierte Messung
            fwhm_approx = 2.355 * (sigma_x + sigma_y) / 2.0
            return StarMeasurement(
                x=float(x),
                y=float(y),
                fwhm=float(fwhm_approx),
                peak=float(peak),
                flux=float(total),
                eccentricity=0.0,
                theta=0.0,
            )

    def analyze_batch(self,
                      images: List[np.ndarray],
                      filepaths: Optional[List[str]] = None,
                      progress_callback=None) -> List[ImageQuality]:
        """
        Analysiert eine Liste von Bildern

        Args:
            images: Liste von Bildern
            filepaths: Optional Liste von Dateipfaden
            progress_callback: Callback (current, total, message)

        Returns:
            Liste von ImageQuality Objekten
        """
        results = []
        total = len(images)

        for i, img in enumerate(images):
            fp = filepaths[i] if filepaths and i < len(filepaths) else ""

            if progress_callback:
                progress_callback(i, total, f"Analysiere Bild {i+1}/{total}...")

            quality = self.analyze_image(img, fp)
            results.append(quality)

        if progress_callback:
            progress_callback(total, total, "Analyse abgeschlossen")

        return results

    def filter_by_quality(self,
                          images: List[np.ndarray],
                          qualities: List[ImageQuality],
                          min_score: float = 30.0,
                          max_fwhm: Optional[float] = None,
                          max_eccentricity: Optional[float] = None,
                          min_stars: int = 5) -> Tuple[List[np.ndarray], List[int]]:
        """
        Filtert Bilder nach Qualitätskriterien

        Args:
            images: Liste von Bildern
            qualities: Zugehörige Qualitätsanalysen
            min_score: Minimaler Qualitäts-Score (0-100)
            max_fwhm: Maximaler FWHM (None = kein Limit)
            max_eccentricity: Maximale Eccentricity (None = kein Limit)
            min_stars: Minimale Sternenzahl

        Returns:
            Tuple (gefilterte Bilder, Indizes der behaltenen Bilder)
        """
        filtered = []
        indices = []

        for i, (img, q) in enumerate(zip(images, qualities)):
            keep = True

            if q.score < min_score:
                keep = False
            if max_fwhm is not None and q.median_fwhm > max_fwhm:
                keep = False
            if max_eccentricity is not None and q.median_eccentricity > max_eccentricity:
                keep = False
            if q.star_count < min_stars:
                keep = False

            if keep:
                filtered.append(img)
                indices.append(i)

        return filtered, indices

    @staticmethod
    def print_report(qualities: List[ImageQuality]):
        """Gibt einen formatierten Report aus"""
        print("\n" + "=" * 80)
        print("BILDQUALITÄTS-REPORT")
        print("=" * 80)
        print(f"{'Datei':<30} {'Sterne':>7} {'FWHM':>7} {'Ecc':>6} {'SNR':>7} {'Score':>7}")
        print("-" * 80)

        for q in qualities:
            name = q.filepath.split('/')[-1].split('\\')[-1][:28] if q.filepath else "Unbekannt"
            print(f"{name:<30} {q.star_count:>7} {q.median_fwhm:>7.2f} "
                  f"{q.median_eccentricity:>6.2f} {q.snr_estimate:>7.1f} {q.score:>7.1f}")

        print("-" * 80)

        if qualities:
            avg_score = np.mean([q.score for q in qualities])
            avg_fwhm = np.mean([q.median_fwhm for q in qualities if q.star_count > 0])
            print(f"Durchschnitt: Score={avg_score:.1f}, FWHM={avg_fwhm:.2f}px")
        print("=" * 80 + "\n")
