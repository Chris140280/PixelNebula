"""
Mosaic Module
Mosaik/Panel-Support: Frames automatisch in Panels gruppieren,
einzeln stacken und zu einem Gesamtbild zusammensetzen

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Optional, Tuple, Callable, Dict

from .alignment import StarAlignment


class MosaicStacker:
    """
    Setzt mehrere Panels (Teilbilder eines großen Himmelsobjekts)
    zu einem Mosaik zusammen.

    Ablauf:
    1. Frames anhand ihrer Stern-Positionen in Panels gruppieren
       (Star-Voting: paarweise Verschiebungen aller Sternpaare)
    2. Jedes Panel individuell stacken
    3. Panels über Stern-Matching + affine Transformation zusammensetzen
    """

    # ==================== OFFSET-SCHÄTZUNG ====================

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)
        img = image.astype(np.float32)
        img_range = img.max() - img.min()
        if img_range > 1e-10:
            img = (img - img.min()) / img_range
        return img

    @staticmethod
    def _vote_translation(ref_stars: np.ndarray,
                          tgt_stars: np.ndarray,
                          bin_size: float = 2.0) -> Tuple[float, float, np.ndarray]:
        """
        Schätzt die Translation zwischen zwei Sternlisten per Voting.

        Alle paarweisen Verschiebungen (Ziel-Stern minus Referenz-Stern)
        werden in ein 2D-Histogramm eingetragen; der wahre Offset erhält
        die meisten Stimmen, weil alle überlappenden Sterne konsistent
        wählen. Falsche Paare verteilen sich gleichmäßig.

        Args:
            ref_stars: (N, 2) Sternpositionen (x, y) im Referenzbild
            tgt_stars: (M, 2) Sternpositionen (x, y) im Zielbild
            bin_size: Histogramm-Bingröße in Pixeln

        Returns:
            Tuple (dx, dy, inlier-paare als (K, 4) Array [ref_x, ref_y, tgt_x, tgt_y])
        """
        empty = np.zeros((0, 4), dtype=np.float32)
        if len(ref_stars) < 3 or len(tgt_stars) < 3:
            return 0.0, 0.0, empty

        # Alle paarweisen Verschiebungen: (N, M, 2)
        disp = tgt_stars[None, :, :] - ref_stars[:, None, :]
        n_ref = len(ref_stars)
        disp_flat = disp.reshape(-1, 2)

        # 2D-Histogramm der Verschiebungen
        min_x, min_y = disp_flat.min(axis=0) - bin_size
        max_x, max_y = disp_flat.max(axis=0) + bin_size
        bins_x = np.arange(min_x, max_x + bin_size, bin_size)
        bins_y = np.arange(min_y, max_y + bin_size, bin_size)

        if len(bins_x) < 2 or len(bins_y) < 2:
            return 0.0, 0.0, empty

        H, xedges, yedges = np.histogram2d(
            disp_flat[:, 0], disp_flat[:, 1], bins=[bins_x, bins_y]
        )

        peak = np.unravel_index(H.argmax(), H.shape)
        center_x = (xedges[peak[0]] + xedges[peak[0] + 1]) / 2.0
        center_y = (yedges[peak[1]] + yedges[peak[1] + 1]) / 2.0

        # Inlier-Paare nahe dem Peak sammeln
        distances = np.sqrt(
            (disp_flat[:, 0] - center_x) ** 2 + (disp_flat[:, 1] - center_y) ** 2
        )
        inlier_mask = distances < bin_size * 1.5

        if np.sum(inlier_mask) < 3:
            return float(center_x), float(center_y), empty

        # Zugehörige Sternpaare rekonstruieren
        pair_indices = np.argwhere(inlier_mask.reshape(len(ref_stars), len(tgt_stars)))
        pairs = np.zeros((len(pair_indices), 4), dtype=np.float32)
        for k, (ri, ti) in enumerate(pair_indices):
            pairs[k] = [ref_stars[ri][0], ref_stars[ri][1],
                        tgt_stars[ti][0], tgt_stars[ti][1]]

        # Verfeinerte Schätzung über Median der Inlier-Verschiebungen
        inlier_disp = disp_flat[inlier_mask]
        dx = float(np.median(inlier_disp[:, 0]))
        dy = float(np.median(inlier_disp[:, 1]))

        return dx, dy, pairs

    @staticmethod
    def compute_offsets(images: List[np.ndarray],
                        reference_index: int = 0,
                        num_stars: int = 80) -> List[Tuple[float, float]]:
        """
        Berechnet die Translation jedes Frames relativ zum Referenzframe
        über Star-Voting (robust bei partieller Überlappung).

        Returns:
            Liste von (dx, dy) Offsets in Pixeln
        """
        aligner = StarAlignment(num_stars=num_stars, threshold=0.05)
        ref_stars = aligner.detect_stars(images[reference_index])

        offsets = []
        for img in images:
            tgt_stars = aligner.detect_stars(img)
            dx, dy, _ = MosaicStacker._vote_translation(ref_stars, tgt_stars)
            offsets.append((dx, dy))

        return offsets

    # ==================== PANEL-GRUPPIERUNG ====================

    @staticmethod
    def group_into_panels(offsets: List[Tuple[float, float]],
                          threshold: float) -> List[List[int]]:
        """
        Gruppiert Frame-Indizes anhand ihrer Offsets in Panels.

        Frames deren Offsets sich um weniger als 'threshold' Pixel
        unterscheiden, gehören zum gleichen Panel.

        Args:
            offsets: Liste von (dx, dy) Offsets
            threshold: Distanz-Schwelle in Pixeln (typisch: 50-70% der Bildbreite)

        Returns:
            Liste von Panels, jedes Panel ist eine Liste von Frame-Indizes
        """
        n = len(offsets)
        if n == 0:
            return []

        # Union-Find für Gruppierung
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i + 1, n):
                dx = offsets[i][0] - offsets[j][0]
                dy = offsets[i][1] - offsets[j][1]
                if np.sqrt(dx * dx + dy * dy) < threshold:
                    union(i, j)

        panels: Dict[int, List[int]] = {}
        for i in range(n):
            root = find(i)
            panels.setdefault(root, []).append(i)

        return list(panels.values())

    # ==================== STITCHING ====================

    @staticmethod
    def _estimate_panel_transform(ref_stars: np.ndarray,
                                  tgt_stars: np.ndarray) -> Optional[np.ndarray]:
        """
        Schätzt die affine Transformation (Rotation, Skalierung, Translation)
        zwischen zwei Panels über Stern-Matching.

        Returns:
            2x3 Transformationsmatrix oder None
        """
        dx, dy, pairs = MosaicStacker._vote_translation(ref_stars, tgt_stars)

        if len(pairs) < 3:
            # Nur Translation bekannt
            return np.float32([[1, 0, dx], [0, 1, dy]])

        src = pairs[:, 2:4].astype(np.float32)  # Ziel-Panel Sterne
        dst = pairs[:, 0:2].astype(np.float32)  # Referenz-Panel Sterne

        # Affine Transformation mit RANSAC (robust gegen Fehlmatches)
        M, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )

        if M is None:
            return np.float32([[1, 0, dx], [0, 1, dy]])

        return M.astype(np.float32)

    @staticmethod
    def stitch_panels(panel_stacks: List[np.ndarray],
                      progress_callback: Optional[Callable[[int, int, str], None]] = None
                      ) -> np.ndarray:
        """
        Setzt gestackte Panels zu einem Mosaik zusammen.

        Verwendet Stern-Matching + affine Transformation (RANSAC) und
        weiches Blending über Distanz-Transform-Gewichte.

        Args:
            panel_stacks: Liste der Panel-Stacks (gleiche Größe)
            progress_callback: Callback für Fortschritt

        Returns:
            Mosaik-Gesamtbild
        """
        if not panel_stacks:
            raise ValueError("Keine Panels zum Zusammensetzen")

        if len(panel_stacks) == 1:
            return panel_stacks[0].astype(np.float32)

        n = len(panel_stacks)
        h, w = panel_stacks[0].shape[:2]
        is_rgb = len(panel_stacks[0].shape) == 3
        channels = panel_stacks[0].shape[2] if is_rgb else 1

        # Leinwand großzügig dimensionieren (3x pro Richtung)
        canvas_w = w * 3
        canvas_h = h * 3
        offset_x = w
        offset_y = h

        accumulator = np.zeros((canvas_h, canvas_w, channels), dtype=np.float64)
        weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float64)

        aligner = StarAlignment(num_stars=100, threshold=0.05)
        ref_stars = aligner.detect_stars(panel_stacks[0])

        # Referenz direkt platzieren
        _accumulate(accumulator, weight_sum, panel_stacks[0],
                    offset_x, offset_y, np.ones((h, w), dtype=np.float32))

        for i in range(1, n):
            if progress_callback:
                progress_callback(i, n, f"Setze Panel {i+1}/{n} zusammen...")

            panel = panel_stacks[i]
            tgt_stars = aligner.detect_stars(panel)

            M = MosaicStacker._estimate_panel_transform(ref_stars, tgt_stars)
            if M is None:
                M = np.float32([[1, 0, 0], [0, 1, 0]])

            # In Leinwand-Koordinaten transformieren
            canvas_transform = np.vstack([M, [0, 0, 1]]).astype(np.float64)
            canvas_transform[0, 2] += offset_x
            canvas_transform[1, 2] += offset_y

            # Panel in die Leinwand warpen
            if is_rgb:
                warped = np.zeros((canvas_h, canvas_w, channels), dtype=np.float32)
                for c in range(channels):
                    warped[:, :, c] = cv2.warpPerspective(
                        panel[:, :, c].astype(np.float32), canvas_transform,
                        (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
            else:
                warped = cv2.warpPerspective(
                    panel.astype(np.float32), canvas_transform,
                    (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
                warped = warped[:, :, None]

            # Gewichtsmaske mit weichem Rand (Distance Transform)
            ones = np.ones((h, w), dtype=np.float32)
            mask_warped = cv2.warpPerspective(
                ones, canvas_transform, (canvas_w, canvas_h),
                flags=cv2.INTER_LINEAR)

            mask_u8 = (mask_warped > 0.5).astype(np.uint8)
            if mask_u8.sum() > 0:
                dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
                feather = np.clip(dist / 25.0, 0, 1).astype(np.float32)
                mask_warped = mask_warped * feather

            for c in range(channels):
                accumulator[:, :, c] += warped[:, :, c] * mask_warped
            weight_sum += mask_warped

        if progress_callback:
            progress_callback(n, n, "Mosaik zusammengesetzt")

        # Normalisieren
        result = np.zeros_like(accumulator, dtype=np.float32)
        valid = weight_sum > 1e-10
        for c in range(channels):
            channel = accumulator[:, :, c]
            out = np.zeros_like(channel, dtype=np.float32)
            out[valid] = channel[valid] / weight_sum[valid]
            result[:, :, c] = out

        if not is_rgb:
            result = result[:, :, 0]

        # Auf den benutzten Bereich zuschneiden
        rows = np.any(weight_sum > 1e-10, axis=1)
        cols = np.any(weight_sum > 1e-10, axis=0)
        if rows.any() and cols.any():
            r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
            c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
            result = result[r0:r1, c0:c1]

        return result


def _accumulate(accumulator: np.ndarray,
                weight_sum: np.ndarray,
                image: np.ndarray,
                offset_x: int,
                offset_y: int,
                weights: np.ndarray):
    """Hilfsfunktion: Bild mit Offset in Akkumulator einrechnen"""
    h, w = image.shape[:2]
    x0 = max(0, offset_x)
    y0 = max(0, offset_y)
    x1 = min(accumulator.shape[1], offset_x + w)
    y1 = min(accumulator.shape[0], offset_y + h)

    if x1 <= x0 or y1 <= y0:
        return

    src_x0 = x0 - offset_x
    src_y0 = y0 - offset_y
    src_x1 = src_x0 + (x1 - x0)
    src_y1 = src_y0 + (y1 - y0)

    region_w = weights[src_y0:src_y1, src_x0:src_x1]

    if len(image.shape) == 3:
        for c in range(image.shape[2]):
            accumulator[y0:y1, x0:x1, c] += \
                image[src_y0:src_y1, src_x0:src_x1, c] * region_w
    else:
        accumulator[y0:y1, x0:x1, 0] += \
            image[src_y0:src_y1, src_x0:src_x1] * region_w

    weight_sum[y0:y1, x0:x1] += region_w
