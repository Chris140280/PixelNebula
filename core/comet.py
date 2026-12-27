"""
Comet Module
Comet-Stacking: Alignment auf einen Kometen statt auf die Sterne

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Optional, Tuple, Callable


class CometTracker:
    """
    Verfolgt einen Kometen über eine stern-alignierte Bildserie.

    Methode: Ein Median-Stack aller Frames verstärkt die fixen Sterne
    und mittelt den wandernden Kometen heraus. Die Differenz jedes
    Frames zum Median-Stack zeigt den Kometen als hellen Blob, der
    von Frame zu Frame verfolgt wird (hellster Residual-Peak im
    Suchradius um die letzte Position, verfeinert über Schwerpunkt).
    """

    def __init__(self,
                 template_size: int = 64,
                 search_radius: int = 300):
        """
        Args:
            template_size: Größe des Auswertungsfensters in Pixeln
            search_radius: Maximaler Suchradius in Pixeln pro Frame
        """
        self.template_size = max(16, int(template_size))
        self.search_radius = max(10, int(search_radius))

    def track(self,
              images: List[np.ndarray],
              reference_index: int,
              comet_pos: Tuple[float, float],
              progress_callback: Optional[Callable[[int, int, str], None]] = None,
              cancel_check: Optional[Callable[[], bool]] = None
              ) -> List[Optional[Tuple[float, float]]]:
        """
        Verfolgt die Kometenposition durch alle Frames.

        Args:
            images: Liste von stern-alignierten Bildern (gleiche Größe)
            reference_index: Index des Referenzbildes
            comet_pos: (x, y) Position des Kometen im Referenzbild
            progress_callback: Callback (current, total, message)
            cancel_check: Funktion die True bei Abbruch zurückgibt

        Returns:
            Liste von (x, y) Positionen pro Frame (None wenn nicht gefunden)
        """
        n = len(images)
        if n == 0:
            return []

        positions: List[Optional[Tuple[float, float]]] = [None] * n
        positions[reference_index] = (float(comet_pos[0]), float(comet_pos[1]))

        if n == 1:
            return positions

        grays = [self._to_gray(img) for img in images]
        h, w = grays[0].shape

        # Median-Stack: Sterne bleiben erhalten, Komet wird herausgemittelt
        if progress_callback:
            progress_callback(0, n, "Erstelle Median-Referenz...")
        stack = np.stack(grays, axis=0)
        median_stack = np.median(stack, axis=0)
        del stack

        half = self.template_size // 2
        last_x, last_y = comet_pos

        for i in range(n):
            if i == reference_index:
                continue
            if cancel_check and cancel_check():
                break
            if progress_callback:
                progress_callback(i, n, f"Tracking Komet {i+1}/{n}...")

            # Residual: dieses Frame minus Median-Referenz
            residual = np.clip(grays[i] - median_stack, 0, None)

            # Suchfenster um die letzte bekannte Position
            sx0 = int(max(0, last_x - self.search_radius))
            sy0 = int(max(0, last_y - self.search_radius))
            sx1 = int(min(w, last_x + self.search_radius))
            sy1 = int(min(h, last_y + self.search_radius))

            if sx1 <= sx0 or sy1 <= sy0:
                positions[i] = (float(last_x), float(last_y))
                continue

            window = residual[sy0:sy1, sx0:sx1]

            if window.max() <= 1e-6:
                # Kein Komet gefunden: Position beibehalten
                positions[i] = (float(last_x), float(last_y))
                continue

            # Hellsten Peak im Fenster finden
            peak_idx = np.unravel_index(window.argmax(), window.shape)
            peak_y, peak_x = peak_idx[0] + sy0, peak_idx[1] + sx0

            # Verfeinern über Schwerpunkt in einem kleinen Fenster um den Peak
            wx0 = int(max(0, peak_x - half))
            wy0 = int(max(0, peak_y - half))
            wx1 = int(min(w, peak_x + half))
            wy1 = int(min(h, peak_y + half))

            sub = residual[wy0:wy1, wx0:wx1]
            total = float(sub.sum())
            if total > 1e-10:
                yy, xx = np.mgrid[wy0:wy1, wx0:wx1]
                cx = float((xx * sub).sum() / total)
                cy = float((yy * sub).sum() / total)
            else:
                cx, cy = float(peak_x), float(peak_y)

            positions[i] = (cx, cy)
            last_x, last_y = cx, cy

        if progress_callback:
            progress_callback(n, n, "Comet-Tracking abgeschlossen")

        return positions

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        """Konvertiert zu 2D float32"""
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)
        img = image.astype(np.float32)
        img_range = img.max() - img.min()
        if img_range > 1e-10:
            img = (img - img.min()) / img_range
        return img


class CometStacker:
    """
    Stackt Bilder auf einen Kometen aligned und kombiniert das Ergebnis
    mit dem stern-alignierten Stack.
    """

    @staticmethod
    def align_on_comet(images: List[np.ndarray],
                       positions: List[Optional[Tuple[float, float]]],
                       reference_index: int = 0,
                       progress_callback: Optional[Callable[[int, int, str], None]] = None
                       ) -> List[np.ndarray]:
        """
        Verschiebt alle Bilder so, dass der Komet auf seiner
        Referenzposition liegt.

        Args:
            images: Liste von Bildern
            positions: Kometenpositionen pro Frame (aus CometTracker)
            reference_index: Index des Referenzbildes
            progress_callback: Callback für Fortschritt

        Returns:
            Liste kometen-alignierter Bilder
        """
        ref_pos = positions[reference_index]
        if ref_pos is None:
            raise ValueError("Keine Referenzposition für den Kometen")

        ref_x, ref_y = ref_pos
        aligned = []
        n = len(images)

        for i, img in enumerate(images):
            if progress_callback:
                progress_callback(i, n, f"Aligniere auf Komet {i+1}/{n}...")

            pos = positions[i]
            if pos is None:
                aligned.append(img)
                continue

            dx = ref_x - pos[0]
            dy = ref_y - pos[1]

            if abs(dx) < 0.01 and abs(dy) < 0.01:
                aligned.append(img)
                continue

            h, w = img.shape[:2]
            M = np.float32([[1, 0, dx], [0, 1, dy]])

            if len(img.shape) == 3:
                shifted = np.zeros_like(img)
                for c in range(img.shape[2]):
                    shifted[:, :, c] = cv2.warpAffine(
                        img[:, :, c], M, (w, h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
            else:
                shifted = cv2.warpAffine(
                    img, M, (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0
                )

            aligned.append(shifted)

        if progress_callback:
            progress_callback(n, n, "Comet-Alignment abgeschlossen")

        return aligned

    @staticmethod
    def combine(star_stack: np.ndarray,
                comet_stack: np.ndarray,
                comet_pos: Tuple[float, float],
                radius: int = 100,
                feather: int = 30) -> np.ndarray:
        """
        Kombiniert stern-alignierten und kometen-alignierten Stack.

        Um die Kometenposition wird der Komet-Stack verwendet
        (Komet scharf, Sterne als Spuren), außerhalb der Stern-Stack
        (Sterne scharf). Der Übergang ist weich (Feather).

        Args:
            star_stack: Auf Sterne alignierter Stack
            comet_stack: Auf Kometen alignierter Stack
            comet_pos: (x, y) Kometenposition im Referenzbild
            radius: Radius des Kometen-Bereichs in Pixeln
            feather: Weichzeichnungsbreite des Übergangs in Pixeln

        Returns:
            Kombiniertes Bild
        """
        h, w = star_stack.shape[:2]
        cx, cy = comet_pos

        # Distanz-Karte um die Kometenposition
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        distance = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)

        # Weiche Maske: 1 im Kometen-Bereich, 0 außerhalb
        inner = max(0, radius - feather)
        outer = radius + feather
        mask = np.clip((outer - distance) / max(outer - inner, 1), 0, 1)
        mask = mask.astype(np.float32)

        if len(star_stack.shape) == 3:
            mask = mask[:, :, None]

        combined = comet_stack.astype(np.float32) * mask + \
            star_stack.astype(np.float32) * (1.0 - mask)

        return combined
