"""
Drizzle Module
Drizzle-Integration für hochaufgelöstes Stacking

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional, Callable
import math


class DrizzleStacker:
    """
    Drizzle Stacking - vergrößert das Bild während des Stackings
    um Auflösungsverlust durch Unterabtastung zu kompensieren.

    Referenz: Fruchter & Hook 2002, "Drizzle: A Method for the Linear
    Reconstruction of Undersampled Images"
    """

    def __init__(self,
                 scale: float = 2.0,
                 pixfrac: float = 1.0,
                 kernel: str = 'square'):
        """
        Args:
            scale: Vergrößerungsfaktor (2.0 = doppelte Auflösung)
            pixfrac: Pixel-Anteil der für Drizzle verwendet wird (0.5-1.0)
                     Kleinere Werte = schärfer aber mehr Rauschen
            kernel: 'square', 'gaussian', 'point'
        """
        self.scale = scale
        self.pixfrac = np.clip(pixfrac, 0.1, 1.0)
        self.kernel = kernel

    def drizzle_image(self,
                      image: np.ndarray,
                      output_shape: Tuple[int, int],
                      offset_x: float = 0.0,
                      offset_y: float = 0.0,
                      weight_map: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Wendet Drizzle auf ein einzelnes Bild an

        Args:
            image: Eingangsbild (H, W)
            output_shape: Zielgröße (H, W) des Ausgabebildes
            offset_x: X-Offset in Ausgabe-Pixeln
            offset_y: Y-Offset in Ausgabe-Pixeln
            weight_map: Optional Gewichtsmap (z.B. für Maskierung)

        Returns:
            Tuple (beitrag, gewicht) - müssen über alle Bilder summiert werden
        """
        h, w = image.shape[:2]
        out_h, out_w = output_shape

        # Ausgabe-Arrays
        output = np.zeros((out_h, out_w), dtype=np.float64)
        weights = np.zeros((out_h, out_w), dtype=np.float64)

        # Skalierungsfaktor
        scale = self.scale
        pixfrac = self.pixfrac

        # Eingangs-Pixel Größe im Ausgabe-Raum
        input_pixel_size = scale * pixfrac

        # Für jeden Eingangs-Pixel
        # (Vektorisiert für Performance)
        y_indices, x_indices = np.meshgrid(
            np.arange(h), np.arange(w), indexing='ij'
        )

        # Ziel-Positionen im Ausgabebild
        out_x = (x_indices + 0.5) * scale + offset_x
        out_y = (y_indices + 0.5) * scale + offset_y

        # Pixel-Größe im Ausgabebild
        half_size = input_pixel_size / 2.0

        # Für jeden Pixel: überlappende Ausgabe-Pixel finden
        # Vereinfachte Version: Nutze cv2.resize mit entsprechender Interpolation
        # und dann Shift

        # Skaliere Bild hoch
        if self.kernel == 'gaussian':
            interpolation = cv2.INTER_CUBIC
        elif self.kernel == 'point':
            interpolation = cv2.INTER_NEAREST
        else:
            interpolation = cv2.INTER_LINEAR

        # Skaliere auf Zielfaktor
        scaled_h = int(h * scale)
        scaled_w = int(w * scale)
        scaled = cv2.resize(image, (scaled_w, scaled_h), interpolation=interpolation)

        # Erstelle Gewichtsmap
        if weight_map is not None:
            scaled_weight = cv2.resize(weight_map, (scaled_w, scaled_h),
                                       interpolation=cv2.INTER_NEAREST)
        else:
            scaled_weight = np.ones_like(scaled)

        # Platziere im Ausgabebild mit Offset
        # Berechne Position
        start_x = int(round(offset_x))
        start_y = int(round(offset_y))

        # Überlappung berechnen
        src_x0 = max(0, -start_x)
        src_y0 = max(0, -start_y)
        src_x1 = min(scaled_w, out_w - start_x)
        src_y1 = min(scaled_h, out_h - start_y)

        dst_x0 = max(0, start_x)
        dst_y0 = max(0, start_y)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        if src_x1 > src_x0 and src_y1 > src_y0:
            output[dst_y0:dst_y1, dst_x0:dst_x1] += \
                scaled[src_y0:src_y1, src_x0:src_x1] * \
                scaled_weight[src_y0:src_y1, src_x0:src_x1]
            weights[dst_y0:dst_y1, dst_x0:dst_x1] += \
                scaled_weight[src_y0:src_y1, src_x0:src_x1]

        return output, weights

    def stack(self,
              images: List[np.ndarray],
              offsets: Optional[List[Tuple[float, float]]] = None,
              output_shape: Optional[Tuple[int, int]] = None,
              weight_maps: Optional[List[np.ndarray]] = None,
              progress_callback: Optional[Callable[[int, int, str], None]] = None
              ) -> np.ndarray:
        """
        Stackt mehrere Bilder mit Drizzle

        Args:
            images: Liste von Eingangsbild (alle gleiche Größe)
            offsets: Liste von (dx, dy) Offsets pro Bild (in Eingangs-Pixeln)
            output_shape: Ausgabegröße (default: scale * input)
            weight_maps: Optionale GewichtsMaps pro Bild
            progress_callback: Callback für Fortschritt

        Returns:
            Gestacktes Drizzle-Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        h, w = images[0].shape[:2]
        n = len(images)

        # Ausgabe-Größe
        if output_shape is None:
            out_h = int(h * self.scale)
            out_w = int(w * self.scale)
        else:
            out_h, out_w = output_shape

        # Offsets default
        if offsets is None:
            offsets = [(0.0, 0.0)] * n

        # Weight maps default
        if weight_maps is None:
            weight_maps = [None] * n

        # Akkumulatoren
        total_output = np.zeros((out_h, out_w), dtype=np.float64)
        total_weights = np.zeros((out_h, out_w), dtype=np.float64)

        for i, img in enumerate(images):
            if progress_callback:
                progress_callback(i, n, f"Drizzle Bild {i+1}/{n}...")

            dx, dy = offsets[i]
            # Offset in Ausgabe-Pixel umrechnen
            offset_x = dx * self.scale
            offset_y = dy * self.scale

            contribution, weights = self.drizzle_image(
                img,
                (out_h, out_w),
                offset_x,
                offset_y,
                weight_maps[i]
            )

            total_output += contribution
            total_weights += weights

        if progress_callback:
            progress_callback(n, n, "Drizzle abgeschlossen")

        # Normalisiere durch Gewichte
        result = np.zeros_like(total_output)
        mask = total_weights > 1e-10
        result[mask] = total_output[mask] / total_weights[mask]

        return result.astype(np.float32)


class AdaptiveDrizzle:
    """
    Erweiterte Drizzle-Implementierung mit echter Pixel-Überlappung.
    Langsamer aber genauer als DrizzleStacker.
    """

    def __init__(self, scale: float = 2.0, pixfrac: float = 0.8):
        self.scale = scale
        self.pixfrac = pixfrac

    def _compute_overlap(self,
                         in_x: float, in_y: float,
                         out_x: float, out_y: float,
                         in_size: float, out_size: float) -> float:
        """Berechnet Überlappungsfläche zwischen Eingangs- und Ausgangs-Pixel"""
        # Eingangs-Pixel Grenzen (im Ausgabe-Koordinatensystem)
        in_x0 = in_x - in_size / 2
        in_x1 = in_x + in_size / 2
        in_y0 = in_y - in_size / 2
        in_y1 = in_y + in_size / 2

        # Ausgangs-Pixel Grenzen
        out_x0 = out_x - out_size / 2
        out_x1 = out_x + out_size / 2
        out_y0 = out_y - out_size / 2
        out_y1 = out_y + out_size / 2

        # Überlappung
        overlap_x = max(0, min(in_x1, out_x1) - max(in_x0, out_x0))
        overlap_y = max(0, min(in_y1, out_y1) - max(in_y0, out_y0))

        return overlap_x * overlap_y

    def stack(self,
              images: List[np.ndarray],
              offsets: Optional[List[Tuple[float, float]]] = None,
              progress_callback: Optional[Callable[[int, int, str], None]] = None
              ) -> np.ndarray:
        """
        Drizzle Stacking mit exakter Pixel-Überlappung
        """
        if not images:
            raise ValueError("Keine Bilder")

        h, w = images[0].shape[:2]
        n = len(images)
        scale = self.scale
        pixfrac = self.pixfrac

        out_h = int(h * scale)
        out_w = int(w * scale)

        if offsets is None:
            offsets = [(0.0, 0.0)] * n

        output = np.zeros((out_h, out_w), dtype=np.float64)
        weights = np.zeros((out_h, out_w), dtype=np.float64)

        # Eingangs-Pixel Größe (geschrumpft um pixfrac) im Ausgabe-Raum
        in_pixel_size = scale * pixfrac
        out_pixel_size = 1.0

        for idx, img in enumerate(images):
            if progress_callback:
                progress_callback(idx, n, f"Adaptive Drizzle {idx+1}/{n}...")

            dx, dy = offsets[idx]

            # Für jeden Eingangs-Pixel
            for y in range(h):
                for x in range(w):
                    value = img[y, x]
                    if value <= 0:
                        continue

                    # Position im Ausgabebild
                    center_x = (x + 0.5 + dx) * scale
                    center_y = (y + 0.5 + dy) * scale

                    # Betroffene Ausgabe-Pixel
                    x0 = int(np.floor(center_x - in_pixel_size / 2))
                    x1 = int(np.ceil(center_x + in_pixel_size / 2))
                    y0 = int(np.floor(center_y - in_pixel_size / 2))
                    y1 = int(np.ceil(center_y + in_pixel_size / 2))

                    for oy in range(max(0, y0), min(out_h, y1 + 1)):
                        for ox in range(max(0, x0), min(out_w, x1 + 1)):
                            overlap = self._compute_overlap(
                                center_x, center_y,
                                ox + 0.5, oy + 0.5,
                                in_pixel_size, out_pixel_size
                            )
                            if overlap > 0:
                                output[oy, ox] += value * overlap
                                weights[oy, ox] += overlap

        if progress_callback:
            progress_callback(n, n, "Drizzle fertig")

        result = np.zeros_like(output)
        mask = weights > 1e-10
        result[mask] = output[mask] / weights[mask]

        return result.astype(np.float32)


def estimate_offsets_from_stars(ref_stars: np.ndarray,
                                 target_stars: np.ndarray) -> Tuple[float, float]:
    """
    Schätzt Translation-Offset zwischen zwei Sternlisten

    Args:
        ref_stars: (N, 2) Array von (x, y) Positionen
        target_stars: (M, 2) Array von (x, y) Positionen

    Returns:
        (dx, dy) Offset
    """
    if len(ref_stars) == 0 or len(target_stars) == 0:
        return 0.0, 0.0

    # Einfachste Methode: Schwerpunkt-Differenz
    ref_center = np.mean(ref_stars, axis=0)
    target_center = np.mean(target_stars, axis=0)

    dx = target_center[0] - ref_center[0]
    dy = target_center[1] - ref_center[1]

    return float(dx), float(dy)
