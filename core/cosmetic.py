"""
Cosmetic Correction Module
Erkennung und Korrektur von Hot- und Cold-Pixeln

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Optional, Tuple, Callable


class CosmeticCorrector:
    """
    Erkennt und korrigiert Hot-Pixel (zu hell) und Cold-Pixel (zu dunkel).

    Ein Pixel gilt als defekt, wenn er deutlich von seiner lokalen
    Umgebung (Median-Filter) abweicht. Defekte Pixel werden durch den
    lokalen Median ersetzt.
    """

    def __init__(self,
                 sigma: float = 5.0,
                 filter_size: int = 3,
                 max_fraction: float = 0.01):
        """
        Args:
            sigma: Schwellenwert in lokalen Standardabweichungen
            filter_size: Größe des Median-Filters (3, 5, ...)
            max_fraction: Maximaler Anteil korrigierter Pixel (0-1)
        """
        self.sigma = sigma
        # OpenCV medianBlur unterstützt float32 nur für k=3 oder k=5
        self.filter_size = 5 if int(filter_size) >= 5 else 3
        self.max_fraction = float(np.clip(max_fraction, 0.0, 0.5))

    def _to_2d(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Konvertiert zu 2D (Graustufen); gibt (bild, war_rgb) zurück"""
        if len(image.shape) == 3:
            return np.mean(image, axis=2), True
        return image, False

    def detect_defects(self,
                       image: np.ndarray,
                       master_dark: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Erkennt defekte Pixel.

        Args:
            image: Eingangsbild (2D oder RGB)
            master_dark: Optionaler Master-Dark; Pixel die auch im Dark
                         auffällig sind, werden bevorzugt erkannt

        Returns:
            Boolean-Maske (True = defekt), Form wie Eingabe (bei RGB: 2D)
        """
        img, was_rgb = self._to_2d(image)
        img = img.astype(np.float32)

        # Lokale Referenz über Median-Filter
        local_median = cv2.medianBlur(img, self.filter_size)
        residual = img - local_median

        # Robuste Rauschschätzung über MAD
        mad = np.median(np.abs(residual - np.median(residual)))
        noise = 1.4826 * mad
        if noise < 1e-10:
            noise = float(np.std(residual))
        if noise < 1e-10:
            return np.zeros(img.shape, dtype=bool)

        threshold = self.sigma * noise
        defects = np.abs(residual) > threshold

        # Mit Master-Dark: auch Pixel erkennen, die im Dark hoch sind
        if master_dark is not None:
            dark_2d, _ = self._to_2d(master_dark)
            dark_2d = dark_2d.astype(np.float32)
            dark_median = cv2.medianBlur(dark_2d, self.filter_size)
            dark_residual = dark_2d - dark_median
            dark_mad = np.median(np.abs(dark_residual - np.median(dark_residual)))
            dark_noise = 1.4826 * dark_mad
            if dark_noise > 1e-10:
                defects |= np.abs(dark_residual) > self.sigma * dark_noise

        # Auf max_fraction begrenzen: extremste Pixel behalten
        max_count = int(self.max_fraction * defects.size)
        count = int(np.sum(defects))
        if count > max_count and max_count > 0:
            magnitude = np.abs(residual)
            flat_indices = np.argpartition(magnitude.ravel(), -max_count)[-max_count:]
            limited = np.zeros(defects.size, dtype=bool)
            limited[flat_indices] = True
            defects = limited.reshape(defects.shape)

        return defects

    def correct_image(self,
                      image: np.ndarray,
                      master_dark: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
        """
        Korrigiert defekte Pixel in einem Bild.

        Args:
            image: Eingangsbild (2D oder RGB)
            master_dark: Optionaler Master-Dark für die Erkennung

        Returns:
            Tuple (korrigiertes Bild, Anzahl korrigierter Pixel)
        """
        defects = self.detect_defects(image, master_dark)
        count = int(np.sum(defects))

        if count == 0:
            return image.copy(), 0

        if len(image.shape) == 3:
            corrected = image.copy().astype(np.float32)
            for c in range(image.shape[2]):
                channel = corrected[:, :, c]
                median = cv2.medianBlur(channel, self.filter_size)
                channel[defects] = median[defects]
                corrected[:, :, c] = channel
            return corrected, count

        corrected = image.copy().astype(np.float32)
        median = cv2.medianBlur(corrected, self.filter_size)
        corrected[defects] = median[defects]
        return corrected, count

    def correct_batch(self,
                      images: List[np.ndarray],
                      master_dark: Optional[np.ndarray] = None,
                      progress_callback: Optional[Callable[[int, int, str], None]] = None,
                      cancel_check: Optional[Callable[[], bool]] = None) -> Tuple[List[np.ndarray], int]:
        """
        Korrigiert eine Liste von Bildern.

        Returns:
            Tuple (korrigierte Bilder, gesamte Anzahl korrigierter Pixel)
        """
        corrected = []
        total_fixed = 0
        total = len(images)

        for i, img in enumerate(images):
            if cancel_check and cancel_check():
                break
            if progress_callback:
                progress_callback(i, total, f"Cosmetic Correction {i+1}/{total}...")

            fixed_img, n = self.correct_image(img, master_dark)
            corrected.append(fixed_img)
            total_fixed += n

        if progress_callback:
            progress_callback(len(corrected), total, "Cosmetic Correction abgeschlossen")

        return corrected, total_fixed
