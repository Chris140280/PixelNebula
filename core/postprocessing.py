"""
Postprocessing Module
Nachbearbeitung gestackter Bilder: Stretching, Hintergrund-Extraktion,
Farbkalibrierung

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import Optional, Tuple
from dataclasses import dataclass


class PostProcessor:
    """
    Nachbearbeitung für gestackte Astro-Bilder:
    1. Hintergrund-Extraktion (Gradienten, Light Pollution)
    2. Farbkalibrierung (Hintergrund-Neutralisierung)
    3. Stretching (arcsinh, Gamma, Histogram)
    """

    # ==================== STRETCHING ====================

    @staticmethod
    def stretch(image: np.ndarray,
                method: str = 'arcsinh',
                black_point: float = 0.0,
                white_point: float = 1.0,
                stretch_factor: float = 10.0,
                gamma: float = 2.2,
                target_background: float = 0.1) -> np.ndarray:
        """
        Wendet Stretching auf ein Bild (0-1) an.

        Args:
            image: Eingangsbild (2D oder RGB, Werte 0-1)
            method: 'linear', 'gamma', 'arcsinh', 'histogram', 'none'
            black_point: Schwarzpunkt (0-1); bei 'auto' wird der Median genutzt
            white_point: Weißpunkt (0-1)
            stretch_factor: Stärke bei arcsinh (höher = stärkerer Stretch)
            gamma: Gamma-Wert bei 'gamma' und 'histogram'
            target_background: Ziel-Hintergrundhelligkeit (0-1)

        Returns:
            Gestretchtes Bild (0-1)
        """
        img = image.astype(np.float32).copy()

        if method == 'none':
            return np.clip(img, 0, 1)

        # Schwarzpunkt bestimmen
        if black_point < 0:
            # Auto: Median als Hintergrund
            if len(img.shape) == 3:
                black_point = float(np.median(np.mean(img, axis=2)))
            else:
                black_point = float(np.median(img))

        if method == 'linear':
            result = np.clip((img - black_point) / (white_point - black_point + 1e-10), 0, 1)

        elif method == 'gamma':
            result = np.clip((img - black_point) / (white_point - black_point + 1e-10), 0, 1)
            result = np.power(result, 1.0 / max(gamma, 0.1))

        elif method == 'arcsinh':
            # Arcsinh-Stretch: linear nahe am Schwarzpunkt, komprimiert Lichter
            x = np.clip(img - black_point, 0, None)
            range_ = max(white_point - black_point, 1e-10)
            stretched = np.arcsinh(x * stretch_factor) / np.arcsinh(range_ * stretch_factor)
            result = np.clip(stretched, 0, 1)

            # Hintergrund auf Zielhelligkeit ziehen
            if target_background > 0:
                if len(result.shape) == 3:
                    current_bg = float(np.median(np.mean(result, axis=2)))
                else:
                    current_bg = float(np.median(result))
                if current_bg > 1e-6:
                    result = np.clip(result * (target_background / current_bg), 0, 1)

        elif method == 'histogram':
            # Histogram-Transformation: Schwarzpunkt, Mittagston, Weißpunkt
            flat = img.ravel()
            low = float(np.percentile(flat, 0.5))
            high = float(np.percentile(flat, 99.5))
            mid = float(np.percentile(flat, 50))

            if black_point > 0:
                low = black_point
            if white_point < 1.0:
                high = white_point

            result = np.clip((img - low) / (high - low + 1e-10), 0, 1)

            # Midtone-Anpassung über Gamma
            if 0 < mid < high and high > low:
                normalized_mid = (mid - low) / (high - low)
                if 0.01 < normalized_mid < 0.99:
                    gamma_auto = np.log(0.5) / np.log(normalized_mid)
                    gamma_auto = float(np.clip(gamma_auto, 0.2, 5.0))
                    result = np.power(result, 1.0 / gamma_auto)

            if gamma != 2.2:
                result = np.power(result, 2.2 / max(gamma, 0.1))

        else:
            raise ValueError(f"Unbekannte Stretch-Methode: {method}")

        return np.clip(result, 0, 1).astype(np.float32)

    # ==================== HINTERGRUND ====================

    @staticmethod
    def _large_median_blur(img: np.ndarray, k: int) -> np.ndarray:
        """
        Median-Filter für große Kernel auf float-Bildern.
        OpenCV medianBlur unterstützt float32 nur bis k=5,
        daher: Downscale -> kleiner Median -> Upscale.
        """
        if k <= 5:
            return cv2.medianBlur(img, k)

        h, w = img.shape[:2]
        factor = max(1, k // 5)
        small_h = max(1, h // factor)
        small_w = max(1, w // factor)

        small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small = cv2.medianBlur(small, 5)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def extract_background(image: np.ndarray,
                           scale: int = 50,
                           method: str = 'median') -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrahiert den großflächigen Hintergrund (Gradienten, Light Pollution).

        Args:
            image: Eingangsbild (2D oder RGB)
            scale: Größe der Hintergrund-Struktur in Pixeln
            method: 'median' (robust, langsam) oder 'gaussian' (schnell)

        Returns:
            Tuple (hintergrund, bild_ohne_hintergrund)
        """
        img = image.astype(np.float32)
        is_rgb = len(img.shape) == 3

        # Scale auf ungerade und mindestens 3 begrenzen
        k = max(3, int(scale) | 1)
        h, w = img.shape[:2]
        k = min(k, min(h, w) // 2 * 2 - 1)
        k = max(k, 3)

        if is_rgb:
            background = np.zeros_like(img)
            for c in range(img.shape[2]):
                if method == 'gaussian':
                    background[:, :, c] = cv2.GaussianBlur(img[:, :, c], (k, k), 0)
                else:
                    background[:, :, c] = PostProcessor._large_median_blur(img[:, :, c], k)
        else:
            if method == 'gaussian':
                background = cv2.GaussianBlur(img, (k, k), 0)
            else:
                background = PostProcessor._large_median_blur(img, k)

        # Hintergrund subtrahieren, Niveau halten
        target = float(np.median(background))
        corrected = img - background + target

        return background, np.clip(corrected, 0, None).astype(np.float32)

    # ==================== FARBKALIBRIERUNG ====================

    @staticmethod
    def neutralize_background(image_rgb: np.ndarray,
                              background_percentile: float = 30.0) -> np.ndarray:
        """
        Neutralisiert den Hintergrund eines RGB-Bildes (Background Neutralization).
        Die Kanal-Verstärkungen werden so angepasst, dass der Hintergrund
        in allen Kanälen gleich hell ist (grauer Hintergrund).

        Args:
            image_rgb: RGB-Bild (H, W, 3), Werte 0-1
            background_percentile: Percentile das als Hintergrund gilt

        Returns:
            Farbkalibriertes Bild
        """
        if len(image_rgb.shape) != 3 or image_rgb.shape[2] != 3:
            return image_rgb.copy()

        img = image_rgb.astype(np.float32).copy()

        # Hintergrund-Schätzung pro Kanal (untere Pixel = Hintergrund + schwache Nebel)
        gains = []
        for c in range(3):
            channel = img[:, :, c]
            bg_level = float(np.percentile(channel, background_percentile))
            gains.append(bg_level)

        gains = np.array(gains, dtype=np.float32)
        mean_gain = float(np.mean(gains))

        if mean_gain < 1e-10:
            return img

        # Kanäle auf gemeinsames Niveau ziehen
        for c in range(3):
            if gains[c] > 1e-10:
                img[:, :, c] *= mean_gain / gains[c]

        return np.clip(img, 0, 1).astype(np.float32)

    @staticmethod
    def calibrate_colors(image_rgb: np.ndarray,
                         neutralize: bool = True,
                         background_percentile: float = 30.0) -> np.ndarray:
        """
        Farbkalibrierung eines RGB-Bildes.
        Aktuell: Hintergrund-Neutralisierung.

        Args:
            image_rgb: RGB-Bild (H, W, 3)
            neutralize: Hintergrund neutralisieren
            background_percentile: Percentile für Hintergrund-Schätzung

        Returns:
            Kalibriertes Bild
        """
        result = image_rgb.astype(np.float32).copy()

        if neutralize:
            result = PostProcessor.neutralize_background(result, background_percentile)

        return result

    # ==================== KOMPLETTE PIPELINE ====================

    @staticmethod
    def process(image: np.ndarray,
                background_extraction: bool = False,
                background_scale: int = 50,
                background_method: str = 'median',
                color_calibration: bool = False,
                stretch_method: str = 'arcsinh',
                stretch_factor: float = 10.0,
                black_point: float = -1.0,
                gamma: float = 2.2,
                target_background: float = 0.1) -> np.ndarray:
        """
        Komplette Nachbearbeitungs-Pipeline.

        Reihenfolge: Hintergrund -> Farbe -> Stretch
        """
        result = image.astype(np.float32).copy()

        # 1. Hintergrund-Extraktion
        if background_extraction:
            _, result = PostProcessor.extract_background(
                result, scale=background_scale, method=background_method
            )

        # 2. Farbkalibrierung (nur bei RGB)
        if color_calibration and len(result.shape) == 3:
            result = PostProcessor.calibrate_colors(result)

        # 3. Stretching
        if stretch_method != 'none':
            if len(result.shape) == 3:
                for c in range(result.shape[2]):
                    result[:, :, c] = PostProcessor.stretch(
                        result[:, :, c],
                        method=stretch_method,
                        black_point=black_point,
                        stretch_factor=stretch_factor,
                        gamma=gamma,
                        target_background=target_background,
                    )
            else:
                result = PostProcessor.stretch(
                    result,
                    method=stretch_method,
                    black_point=black_point,
                    stretch_factor=stretch_factor,
                    gamma=gamma,
                    target_background=target_background,
                )

        return np.clip(result, 0, 1).astype(np.float32)


# ==================== VISUELLE NACHTBEARBEITUNG ====================

@dataclass
class VisualAdjustments:
    """Parameter fuer die visuelle (interaktive) Nachbearbeitung"""
    stretch_method: str = 'histogram'  # 'none', 'linear', 'gamma', 'arcsinh', 'histogram'
    black_point: float = 0.0       # 0-1
    white_point: float = 1.0       # 0-1
    midtones: float = 0.5          # 0.05-0.95 (HT-Stil: kleiner = heller)
    stretch_factor: float = 10.0   # arcsinh
    gamma: float = 2.2             # gamma-Methode
    saturation: float = 1.0        # 0=grau, 1=original, >1 verstaerkt
    scnr: float = 0.0              # 0-1 Gruenreduktion (SCNR)
    background_neutralize: bool = False
    background_extract: bool = False
    background_strength: float = 1.0  # 0-1
    background_scale: int = 50


def apply_scnr(image_rgb: np.ndarray, strength: float) -> np.ndarray:
    """
    SCNR (Subtractive Chromatic Noise Reduction) - reduziert den
    gruenen Farbstich, der bei Astroaufnahmen durch die Bayer-Matrix
    und atmosphärische Dispersion typisch ist.

    Klassisches SCNR: Gruenkanal wird auf max(Rot, Blau) begrenzt.
    strength 0 = aus, 1 = volle SCNR.
    """
    if len(image_rgb.shape) != 3 or image_rgb.shape[2] != 3 or strength <= 0:
        return image_rgb

    img = image_rgb.astype(np.float32)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    max_rb = np.maximum(r, b)
    g_new = g + (np.minimum(g, max_rb) - g) * float(np.clip(strength, 0, 1))

    out = img.copy()
    out[:, :, 1] = g_new
    return out


def adjust_saturation(image_rgb: np.ndarray, factor: float) -> np.ndarray:
    """
    Saettigung anpassen. factor 0 = Graustufen, 1 = original, >1 = verstaerkt.
    """
    if len(image_rgb.shape) != 3 or image_rgb.shape[2] != 3:
        return image_rgb

    img = image_rgb.astype(np.float32)
    lum = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])
    lum = lum[:, :, None]
    out = lum + (img - lum) * float(factor)
    return np.clip(out, 0, 1).astype(np.float32)


def stretch_histogram_ht(image: np.ndarray,
                         black_point: float = 0.0,
                         white_point: float = 1.0,
                         midtones: float = 0.5) -> np.ndarray:
    """
    Histogramm-Transformation im PixInsight-HT-Stil:
    Schwarzpunkt, Mitteltone (Gamma aus Position abgeleitet), Weisspunkt.

    midtones 0.5 = neutral; kleinere Werte hellen die Mitteltone auf.
    """
    img = image.astype(np.float32)
    bp = float(np.clip(black_point, 0, 0.99))
    wp = float(np.clip(white_point, bp + 0.01, 1.0))

    x = np.clip((img - bp) / (wp - bp + 1e-10), 0, 1)

    m = float(np.clip(midtones, 0.05, 0.95))
    if abs(m - 0.5) > 1e-6:
        gamma_m = np.log(0.5) / np.log(m)
        x = np.power(x, gamma_m)

    return np.clip(x, 0, 1).astype(np.float32)


def apply_visual(image: np.ndarray, adj: VisualAdjustments) -> np.ndarray:
    """
    Einheitliche Pipeline fuer die visuelle Nachbearbeitung.
    Wird identisch fuer Live-Vorschau (verkleinert) und Speicherung
    (volle Aufloesung) verwendet -> WYSIWYG.

    Reihenfolge (astro-ueblich):
    1. Hintergrund extrahieren (Gradienten)
    2. Hintergrund neutralisieren (Farbe)
    3. Stretching
    4. SCNR + Saettigung (im Display-Raum)
    """
    img = image.astype(np.float32).copy()
    is_rgb = len(img.shape) == 3 and img.shape[2] == 3

    # 1. Hintergrund-Extraktion
    if adj.background_extract and adj.background_strength > 0:
        _, corrected = PostProcessor.extract_background(
            img, scale=adj.background_scale, method='gaussian'
        )
        # Stärke mischen
        img = img + (corrected - img) * float(np.clip(adj.background_strength, 0, 1))
        img = np.clip(img, 0, None)

    # 2. Hintergrund-Neutralisierung
    if adj.background_neutralize and is_rgb:
        img = PostProcessor.neutralize_background(img)

    # 3. Stretching
    method = adj.stretch_method
    if method == 'histogram':
        if is_rgb:
            for c in range(3):
                img[:, :, c] = stretch_histogram_ht(
                    img[:, :, c], adj.black_point, adj.white_point, adj.midtones
                )
        else:
            img = stretch_histogram_ht(img, adj.black_point, adj.white_point, adj.midtones)
    elif method == 'arcsinh':
        if is_rgb:
            for c in range(3):
                img[:, :, c] = PostProcessor.stretch(
                    img[:, :, c], method='arcsinh',
                    black_point=adj.black_point,
                    stretch_factor=adj.stretch_factor,
                    target_background=0,
                )
        else:
            img = PostProcessor.stretch(
                img, method='arcsinh',
                black_point=adj.black_point,
                stretch_factor=adj.stretch_factor,
                target_background=0,
            )
    elif method == 'gamma':
        if is_rgb:
            for c in range(3):
                img[:, :, c] = PostProcessor.stretch(
                    img[:, :, c], method='gamma',
                    black_point=adj.black_point,
                    white_point=adj.white_point,
                    gamma=adj.gamma,
                )
        else:
            img = PostProcessor.stretch(
                img, method='gamma',
                black_point=adj.black_point,
                white_point=adj.white_point,
                gamma=adj.gamma,
            )
    elif method == 'linear':
        if is_rgb:
            for c in range(3):
                img[:, :, c] = PostProcessor.stretch(
                    img[:, :, c], method='linear',
                    black_point=adj.black_point,
                    white_point=adj.white_point,
                )
        else:
            img = PostProcessor.stretch(
                img, method='linear',
                black_point=adj.black_point,
                white_point=adj.white_point,
            )
    # 'none': kein Stretching

    img = np.clip(img, 0, 1)

    # 4. SCNR + Saettigung (nur RGB, im Display-Raum)
    if is_rgb:
        if adj.scnr > 0:
            img = apply_scnr(img, adj.scnr)
        if abs(adj.saturation - 1.0) > 1e-6:
            img = adjust_saturation(img, adj.saturation)

    return np.clip(img, 0, 1).astype(np.float32)
