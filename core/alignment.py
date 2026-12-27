"""
Alignment Module
Erkennt Sterne und richtet Bilder automatisch aufeinander aus

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional
from itertools import combinations
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.transform import warp, AffineTransform, SimilarityTransform
import warnings
warnings.filterwarnings('ignore')


class StarAlignment:
    """Automatische Sterne-Erkennung und Bildausrichtung"""

    def __init__(self,
                 min_sigma: float = 1.0,
                 max_sigma: float = 10.0,
                 threshold: float = 0.1,
                 num_stars: int = 50):
        """
        Args:
            min_sigma: Minimaler Sigma-Wert für Sternenerkennung
            max_sigma: Maximaler Sigma-Wert für Sternenerkennung
            threshold: Schwellenwert für Sternegkennung (0-1)
            num_stars: Anzahl der zu erkennden Sterne
        """
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.threshold = threshold
        self.num_stars = num_stars

    def detect_stars(self, image: np.ndarray) -> np.ndarray:
        """
        Erkennt Sterne in einem Bild

        Args:
            image: Eingangsbild (2D Array)

        Returns:
            Array von Sternpositionen (x, y)
        """
        # Normalisiere Bild
        img = image.copy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-10)

        # Gaußscher Filter für Rauschunterdrückung
        img_smooth = ndimage.gaussian_filter(img, sigma=1.0)

        # Lokale Maxima finden (Sterne sind helle Punkte)
        coordinates = peak_local_max(
            img_smooth,
            min_distance=5,
            threshold_abs=self.threshold,
            exclude_border=10
        )

        if len(coordinates) == 0:
            return np.array([])

        # Helligkeit der gefundenen Maxima
        brightness = img_smooth[coordinates[:, 0], coordinates[:, 1]]

        # Sortiere nach Helligkeit und nehme die hellsten
        sorted_indices = np.argsort(brightness)[::-1]
        coordinates = coordinates[sorted_indices[:self.num_stars]]

        # Konvertiere zu (x, y) Format
        stars = coordinates[:, [1, 0]]  # Tausche y,x zu x,y

        return stars

    def detect_stars_with_flux(self,
                               image: np.ndarray,
                               num_stars: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Robuste Sternendetektion mit Subpixel-Genauigkeit.

        Der Hintergrund wird per Gaußfilter geschätzt und subtrahiert
        (unempfindlich gegen Gradienten und neblige Bereiche), die Maxima
        werden über den Schwerpunkt in einem 7x7-Fenster verfeinert.

        Args:
            image: Eingangsbild (2D oder RGB)
            num_stars: Anzahl der hellesten Sterne, die behalten werden

        Returns:
            Tuple (positionen (N,2) als (x,y) float64, fluxes (N,))
        """
        n_keep = num_stars or self.num_stars
        gray = self._to_gray_float(image)

        # Hintergrund subtrahieren (grober Gaußfilter, separabel -> schnell)
        background = ndimage.gaussian_filter(gray, sigma=8.0)
        sub = gray - background

        # Robuste Rauschschätzung über MAD
        med = float(np.median(sub))
        mad = float(np.median(np.abs(sub - med)))
        noise = 1.4826 * mad
        threshold = med + max(5.0 * noise, 1e-4)

        coordinates = peak_local_max(
            sub,
            min_distance=5,
            threshold_abs=threshold,
            exclude_border=False,
        )

        if len(coordinates) == 0:
            return np.empty((0, 2)), np.empty(0)

        # Subpixel-Verfeinerung über Schwerpunkt in 7x7-Fenster
        h, w = sub.shape
        half = 3
        refined: List[Tuple[float, float]] = []
        fluxes: List[float] = []
        for y, x in coordinates:
            y0, y1 = max(0, y - half), min(h, y + half + 1)
            x0, x1 = max(0, x - half), min(w, x + half + 1)
            window = sub[y0:y1, x0:x1]
            weights = np.clip(window, 0.0, None)
            total = float(weights.sum())
            if total <= 0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            cy = float((yy * weights).sum() / total)
            cx = float((xx * weights).sum() / total)
            refined.append((cx, cy))
            fluxes.append(total)

        if not refined:
            return np.empty((0, 2)), np.empty(0)

        positions = np.array(refined, dtype=np.float64)
        flux_arr = np.array(fluxes, dtype=np.float64)

        # Hellste Sterne behalten
        order = np.argsort(flux_arr)[::-1][:n_keep]
        return positions[order], flux_arr[order]

    @staticmethod
    def _triangle_invariants(points: np.ndarray,
                             max_stars: int = 12,
                             min_side: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Berechnet translations-/rotations-/skalierungsinvariante Dreiecks-
        Deskriptoren aus den hellsten Sternen.

        Returns:
            (invariants (M,2), vertices (M,3))
            invariants: (kuerzeste/längste Seite, mittlere/längste Seite)
            vertices: Eckpunkt-Indizes, sortiert nach Laenge der
                      gegenueberliegenden Seite (eindeutig bei ungleichen Seiten)
        """
        pts = points[:max_stars]
        inv_list: List[Tuple[float, float]] = []
        vert_list: List[Tuple[int, int, int]] = []

        for i, j, k in combinations(range(len(pts)), 3):
            p1, p2, p3 = pts[i], pts[j], pts[k]
            a = float(np.hypot(*(p2 - p3)))  # Seite gegenüber p1
            b = float(np.hypot(*(p1 - p3)))  # Seite gegenüber p2
            c = float(np.hypot(*(p1 - p2)))  # Seite gegenüber p3
            sides = np.array([a, b, c])
            longest = float(sides.max())
            if longest < min_side:
                continue
            s = np.sort(sides)
            # Dreiecke mit fast gleich langen Seiten sind mehrdeutig -> überspringen
            if (s[2] - s[1]) < 0.05 * s[2] or (s[1] - s[0]) < 0.05 * s[2]:
                continue
            order = np.argsort(sides)
            verts = (i, j, k)
            vert_list.append(tuple(verts[o] for o in order))
            inv_list.append((s[0] / s[2], s[1] / s[2]))

        if not inv_list:
            return np.empty((0, 2)), np.empty((0, 3), dtype=int)
        return np.array(inv_list), np.array(vert_list, dtype=int)

    def match_stars(self,
                    reference_stars: np.ndarray,
                    target_stars: np.ndarray,
                    tolerance: float = 0.02,
                    min_votes: int = 3,
                    max_pairs: int = 60) -> np.ndarray:
        """
        Matcht Sterne über invariante Dreiecks-Deskriptoren mit Voting.
        Robust gegen unterschiedliche Helligkeitsreihenfolgen und Ausreißer.

        Returns:
            Array (M,2) mit Index-Paaren (ref_index, tgt_index),
            sortiert nach Stimmen (absteigend), max. max_pairs
        """
        ref_inv, ref_vert = self._triangle_invariants(reference_stars)
        tgt_inv, tgt_vert = self._triangle_invariants(target_stars)
        if len(ref_inv) == 0 or len(tgt_inv) == 0:
            return np.empty((0, 2), dtype=int)

        votes = {}
        for t in range(len(tgt_inv)):
            diff = np.abs(ref_inv - tgt_inv[t])
            matches = np.where((diff[:, 0] < tolerance) & (diff[:, 1] < tolerance))[0]
            for r in matches:
                for c in range(3):
                    pair = (int(ref_vert[r, c]), int(tgt_vert[t, c]))
                    votes[pair] = votes.get(pair, 0) + 1

        # Nach Stimmen sortieren, schwache Kandidatem verwerfen
        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        pairs = [p for p, v in ranked if v >= min_votes][:max_pairs]
        if not pairs:
            return np.empty((0, 2), dtype=int)
        return np.array(pairs, dtype=int)

    @staticmethod
    def _ransac_similarity(src: np.ndarray,
                           dst: np.ndarray,
                           residual_threshold: float = 2.0,
                           max_trials: int = 500,
                           min_samples: int = 2) -> Tuple[SimilarityTransform, np.ndarray]:
        """
        RANSAC für eine Similarity-Transformation (Translation + Rotation + Skalierung)
        """
        best_model = None
        best_inliers = None
        best_count = 0

        n = len(src)
        if n < min_samples:
            raise ValueError("Nicht genug Punkte für Transformation")

        rng = np.random.default_rng(42)  # deterministisch

        for _ in range(max_trials):
            indices = rng.choice(n, min_samples, replace=False)
            try:
                model = SimilarityTransform()
                if not model.estimate(src[indices], dst[indices]):
                    continue
            except Exception:
                continue

            residuals = np.sqrt(np.sum((model(src) - dst) ** 2, axis=1))
            inliers = residuals < residual_threshold
            count = int(np.sum(inliers))

            if count > best_count:
                best_count = count
                best_model = model
                best_inliers = inliers

        if best_model is None or best_count < min_samples:
            raise ValueError("Keine gültige Transformation gefunden")

        # Verfeinere mit allen Inliers
        if best_inliers is not None and np.sum(best_inliers) >= min_samples:
            best_model.estimate(src[best_inliers], dst[best_inliers])

        return best_model, best_inliers

    @staticmethod
    def _guided_refine(model: SimilarityTransform,
                       reference_stars: np.ndarray,
                       target_stars: np.ndarray,
                       max_dist: float = 3.0) -> Optional[SimilarityTransform]:
        """
        Guided Refinement: Projiziert ALLE Ziel-Sterne mit dem groben Modell
        und ordnet sie den naechsten Referenz-Sternen zu. Daraus wird das
        Modell neu geschaetzt (deutlich mehr Inliers als beim Dreiecks-Matching).
        """
        if len(reference_stars) < 3 or len(target_stars) < 3:
            return None
        try:
            proj = model(target_stars)
            d, j = cKDTree(reference_stars).query(proj)
            mask = d < max_dist
            if int(mask.sum()) < 3:
                return None
            refined = SimilarityTransform()
            if not refined.estimate(target_stars[mask], reference_stars[j[mask]]):
                return None
            res = np.sqrt(np.sum(
                (refined(target_stars[mask]) - reference_stars[j[mask]]) ** 2, axis=1))
            if float(np.median(res)) > 1.5:
                return None
            return refined
        except Exception:
            return None

    def find_transform(self,
                       reference_stars: np.ndarray,
                       target_stars: np.ndarray) -> Optional[SimilarityTransform]:
        """
        Findet die Similarity-Transformation, die target_stars auf
        reference_stars abbildet (Translation + Rotation + Skalierung,
        beliebiges Zentrum).

        Sterne werden über invariante Dreiecks-Deskriptoren gematcht,
        danach folgt RANSAC und ein Guided Refinement über alle Sterne.

        Returns:
            SimilarityTransform oder None wenn nicht gefunden
        """
        self.last_match_info = {'pairs': 0, 'inliers': 0}

        if len(reference_stars) < 3 or len(target_stars) < 3:
            return None

        try:
            pairs = self.match_stars(reference_stars, target_stars)
            self.last_match_info['pairs'] = len(pairs)
            if len(pairs) < 3:
                return None

            ref_pts = reference_stars[pairs[:, 0]]
            tgt_pts = target_stars[pairs[:, 1]]

            model, inliers = self._ransac_similarity(tgt_pts, ref_pts)
            n_inliers = int(np.sum(inliers)) if inliers is not None else 0
            if n_inliers < 3:
                return None

            # Guided Refinement über alle detektierten Sterne
            refined = self._guided_refine(model, reference_stars, target_stars)
            if refined is not None:
                model = refined
                proj = model(target_stars)
                d, _ = cKDTree(reference_stars).query(proj)
                n_inliers = int((d < 3.0).sum())

            self.last_match_info['inliers'] = n_inliers
            if n_inliers < 3:
                return None
            return model
        except Exception as e:
            print(f"Transformationsfehler: {e}")
            return None

    def align_image(self,
                    image: np.ndarray,
                    transform: AffineTransform,
                    reference_shape: Tuple[int, int]) -> np.ndarray:
        """
        Wendet Transformation auf ein Bild an

        Args:
            image: Zu transformierendes Bild
            transform: Die Transformation
            reference_shape: Form des Referenzbildes (height, width)

        Returns:
            Ausgerichtetes Bild
        """
        # Wende inverse Transformation an (warp braucht inverse Map)
        aligned = warp(
            image,
            inverse_map=transform.inverse,
            output_shape=reference_shape,
            order=1,
            mode='constant',
            cval=0.0,
            preserve_range=True
        )
        return aligned

    def align_stars(self,
                    images: List[np.ndarray],
                    reference_index: int = 0,
                    num_stars: Optional[int] = None,
                    cancel_check=None,
                    progress_callback=None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Robustes sternbasiertes Alignment: Translation + Rotation + Skalierung
        mit beliebigem Zentrum (aus den Sternpositionen geschätzt, nicht
        starr um die Bildmitte).

        Pro Frame:
        1. Sterne detektieren (hintergrundsubtrahiert, Subpixel-Schwerpunkt)
        2. Sterne über invariante Dreiecks-Deskriptoren matchen
        3. Similarity-Transformation per RANSAC schätzen
        4. Bild und Gültigkeitsmaske in einem Warp anwenden

        Args:
            images: Liste von Bildern (gleiche Größe)
            reference_index: Index des Referenzbildes
            num_stars: Anzahl der zu verwendenden Sterne
            cancel_check: Optional Abbruch-Funktion
            progress_callback: Optional Callback (current, total, message)

        Returns:
            Tuple (ausgerichtete Bilder, Gültigkeitsmasken)
            Masken: 1 = gültiger Pixel, 0 = durch Warpen entstandener Rand
        """
        n = len(images)
        if n == 0:
            return [], []

        reference = images[reference_index]
        h, w = reference.shape[:2]
        ones = np.ones((h, w), dtype=np.float32)

        print("Erkenne Sterne im Referenzbild...")
        ref_stars, _ = self.detect_stars_with_flux(reference, num_stars)
        print(f"Gefunden: {len(ref_stars)} Sterne")

        if len(ref_stars) < 3:
            print("Warnung: Zu wenige Sterne im Referenzbild. Überspringe Alignment.")
            return list(images), [ones.copy() for _ in images]

        aligned: List[Optional[np.ndarray]] = [None] * n
        masks: List[Optional[np.ndarray]] = [None] * n
        aligned[reference_index] = reference
        masks[reference_index] = ones

        for i, img in enumerate(images):
            if i == reference_index:
                continue

            if cancel_check is not None and cancel_check():
                print("Stern-Alignment abgebrochen.")
                break

            if progress_callback is not None:
                progress_callback(i, n, f"Stern-Alignment Bild {i+1}/{n}...")

            stars, _ = self.detect_stars_with_flux(img, num_stars)

            if len(stars) < 3:
                print(f"Bild {i+1}: zu wenige Sterne ({len(stars)}), übersprungen.")
                aligned[i] = img
                masks[i] = ones
                continue

            model = self.find_transform(ref_stars, stars)

            if model is None:
                print(f"Bild {i+1}: keine Transformation gefunden, übersprungen.")
                aligned[i] = img
                masks[i] = ones
                continue

            # cv2.warpAffine interpretiert M als Quelle->Ziel-Abbildung
            # (wird intern invertiert). model bildet Ziel->Referenz ab,
            # also genau die benoetigte Richtung.
            M = model.params[:2].astype(np.float32)
            aligned[i] = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
            warped_ones = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_LINEAR)
            masks[i] = (warped_ones > 0.5).astype(np.float32)

            info = getattr(self, 'last_match_info', {})
            print(f"Bild {i+1}: Winkel={np.degrees(model.rotation):+.2f}°, "
                  f"Shift=({model.translation[0]:+.1f},{model.translation[1]:+.1f}), "
                  f"Scale={model.scale:.4f}, "
                  f"Inliers={info.get('inliers', 0)}/{info.get('pairs', 0)}")

        if progress_callback is not None:
            progress_callback(n, n, "Stern-Alignment abgeschlossen")

        keep = [k for k in range(n) if aligned[k] is not None]
        return [aligned[k] for k in keep], [masks[k] for k in keep]

    def align_to_reference(self,
                           images: List[np.ndarray],
                           reference_index: int = 0,
                           cancel_check=None) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Richtet alle Bilder auf ein Referenzbild aus

        Args:
            images: Liste von Bildern
            reference_index: Index des Referenzbildes
            cancel_check: Optional Funktion die True bei Abbruch zurückgibt

        Returns:
            Tuple von (ausgerichtete Bilder, Referenzbild)
        """
        if len(images) == 0:
            return [], None

        reference = images[reference_index]
        ref_shape = reference.shape[:2]

        # Erkenne Sterne im Referenzbild
        print("Erkenne Sterne im Referenzbild...")
        ref_stars = self.detect_stars(reference)
        print(f"Gefunden: {len(ref_stars)} Sterne")

        if len(ref_stars) < 3:
            print("Warnung: Zu wenige Sterne im Referenzbild gefunden. Überspringe Alignment.")
            return images, reference

        aligned_images = [reference]  # Referenzbild bleibt unverändert

        for i, img in enumerate(images):
            if i == reference_index:
                continue

            if cancel_check is not None and cancel_check():
                print("Alignment abgebrochen.")
                break

            print(f"Richte Bild {i+1}/{len(images)} aus...")

            # Erkenne Sterne
            stars = self.detect_stars(img)

            if len(stars) < 3:
                print(f"  Warnung: Zu wenige Sterne in Bild {i+1}. Überspringe.")
                aligned_images.append(img)
                continue

            # Finde Transformation
            transform = self.find_transform(ref_stars, stars)

            if transform is None:
                print(f"  Warnung: Keine Transformation für Bild {i+1} gefunden.")
                aligned_images.append(img)
                continue

            # Wende Transformation an
            aligned = self.align_image(img, transform, ref_shape)
            aligned_images.append(aligned)
            print(f"  OK - {len(stars)} Sterne erkannt")

        return aligned_images, reference

    def align_simple_translation(self,
                                  images: List[np.ndarray],
                                  reference_index: int = 0,
                                  cancel_check=None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Einfaches Alignment nur über Translation (schneller, weniger genau)
        Nutzt Phase Correlation

        Returns:
            Tuple (ausgerichtete Bilder, Gültigkeitsmasken)
        """
        if len(images) == 0:
            return [], []

        reference = images[reference_index].astype(np.float32)
        h, w = reference.shape[:2]
        ones = np.ones((h, w), dtype=np.float32)
        aligned = [reference]
        masks = [ones]

        for i, img in enumerate(images):
            if i == reference_index:
                continue

            if cancel_check is not None and cancel_check():
                print("Alignment abgebrochen.")
                break

            img_float = img.astype(np.float32)

            # Phase Correlation für Translation.
            # WICHTIG: phaseCorrelate(ref, img) liefert den Shift von img
            # relativ zu ref; zur Korrektur muss mit NEGATIVEM Vorzeichen
            # verschoben werden (empirisch verifiziert).
            (dx, dy), response = cv2.phaseCorrelate(reference, img_float)

            # Erstelle Transformationsmatrix (Korrektur = -Shift)
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            shifted = cv2.warpAffine(img_float, M, (w, h))
            warped_ones = cv2.warpAffine(ones, M, (w, h))

            aligned.append(shifted)
            masks.append((warped_ones > 0.5).astype(np.float32))
            print(f"Bild {i+1}: Verschiebung dx={dx:.2f}, dy={dy:.2f}")

        return aligned, masks

    # ==================== ROTATIONS-KORREKTUR ====================

    @staticmethod
    def _to_gray_float(image: np.ndarray) -> np.ndarray:
        """Konvertiert zu normalisiertem 2D-float32 (für Phasenkorrelation)"""
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)
        img = image.astype(np.float32)
        img_range = img.max() - img.min()
        if img_range > 1e-10:
            img = (img - img.min()) / img_range
        return img

    @staticmethod
    def estimate_rotation_angle(ref_gray: np.ndarray,
                                tgt_gray: np.ndarray,
                                max_angle: float = 15.0,
                                coarse_step: float = 1.0,
                                fine_step: float = 0.1,
                                search_max_size: int = 320) -> Tuple[float, float]:
        """
        Schätzt den Korrektur-Rotationswinkel für ein Zielbild.

        Methode: Grob-zu-Fein-Suche über Kandidatenwinkel. Für jeden
        Winkel wird das Zielbild um das Bildzentrum gedreht und die
        Phasenkorrelations-Antwort mit dem Referenzbild bewertet.
        Der Winkel mit der besten Antwort ist die Korrektur.

        Args:
            ref_gray: Referenzbild (2D, float, normalisiert)
            tgt_gray: Zielbild (2D, float, normalisiert)
            max_angle: Maximaler Suchwinkel in Grad (±)
            coarse_step: Schrittweite der Grobsuche in Grad
            fine_step: Schrittweite der Feinsuche in Grad
            search_max_size: Max. Kantenlänge für die Suche (Performance)

        Returns:
            Tuple (korrektur_winkel_grad, beste_antwort)
        """
        h, w = ref_gray.shape
        scale = min(1.0, search_max_size / max(h, w))

        if scale < 1.0:
            new_w = max(16, int(w * scale))
            new_h = max(16, int(h * scale))
            ref_s = cv2.resize(ref_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            tgt_s = cv2.resize(tgt_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            ref_s, tgt_s = ref_gray, tgt_gray

        sh, sw = ref_s.shape
        center = (sw / 2.0, sh / 2.0)

        def score(angle: float) -> float:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(tgt_s, M, (sw, sh))
            try:
                _, response = cv2.phaseCorrelate(ref_s, rotated)
            except cv2.error:
                return -1.0
            return float(response)

        # Grobsuche über den gesamten Bereich
        best_angle = 0.0
        best_score = -1.0
        angle = -max_angle
        while angle <= max_angle + 1e-9:
            s = score(angle)
            if s > best_score:
                best_score = s
                best_angle = angle
            angle += coarse_step

        # Feinsuche um den besten Grobwert
        fine_start = max(-max_angle, best_angle - coarse_step)
        fine_end = min(max_angle, best_angle + coarse_step)
        angle = fine_start
        while angle <= fine_end + 1e-9:
            s = score(angle)
            if s > best_score:
                best_score = s
                best_angle = angle
            angle += fine_step

        return best_angle, best_score

    def align_with_rotation(self,
                            images: List[np.ndarray],
                            reference_index: int = 0,
                            max_angle: float = 15.0,
                            cancel_check=None,
                            progress_callback=None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Alignment mit Rotationskorrektur (gegen Bildfeldrotation).

        Pro Frame:
        1. Korrekturwinkel über Rotationssuche + Phasenkorrelation schätzen
        2. Zielbild um das Bildzentrum zurückdrehen
        3. Rest-Translation per Phasenkorrelation schätzen
        4. Beides in einer einzigen Warp-Operation anwenden
           (vermeidet doppeltes Interpolieren)

        Args:
            images: Liste von Bildern (gleiche Größe)
            reference_index: Index des Referenzbildes
            max_angle: Maximaler Suchwinkel in Grad (±)
            cancel_check: Optional Abbruch-Funktion
            progress_callback: Optional Callback (current, total, message)

        Returns:
            Tuple (ausgerichtete Bilder, Gültigkeitsmasken)
        """
        if len(images) == 0:
            return [], []

        reference = images[reference_index]
        ref_gray = self._to_gray_float(reference)
        h, w = ref_gray.shape
        center = (w / 2.0, h / 2.0)
        n = len(images)
        ones = np.ones((h, w), dtype=np.float32)

        aligned: List[Optional[np.ndarray]] = [None] * n
        masks: List[Optional[np.ndarray]] = [None] * n
        aligned[reference_index] = reference
        masks[reference_index] = ones

        for i, img in enumerate(images):
            if i == reference_index:
                continue

            if cancel_check is not None and cancel_check():
                print("Rotations-Alignment abgebrochen.")
                break

            if progress_callback is not None:
                progress_callback(i, n, f"Rotations-Alignment Bild {i+1}/{n}...")

            tgt_gray = self._to_gray_float(img)

            # 1. Korrekturwinkel schätzen
            angle, score = self.estimate_rotation_angle(
                ref_gray, tgt_gray, max_angle=max_angle
            )

            # 2. In voller Auflösung zurückdrehen
            M_rot = cv2.getRotationMatrix2D(center, angle, 1.0)
            derotated = cv2.warpAffine(tgt_gray, M_rot, (w, h))

            # 3. Rest-Translation schätzen (Korrektur = -Shift)
            try:
                (dx, dy), response = cv2.phaseCorrelate(ref_gray, derotated)
            except cv2.error:
                dx = dy = 0.0

            # 4. Kombinierte Matrix (cv2: M bildet Quelle->Ziel ab):
            #    erst rotieren (M_rot), dann um (-dx,-dy) verschieben
            #    -> M_total = T(-dx,-dy) @ M_rot
            M_rot3 = np.vstack([M_rot, [0.0, 0.0, 1.0]])
            T = np.array([[1.0, 0.0, -dx],
                          [0.0, 1.0, -dy],
                          [0.0, 0.0, 1.0]])
            M_total = (T @ M_rot3)[:2].astype(np.float32)

            # Ein einziger Warp auf das Originalbild (alle Kanäle)
            aligned[i] = cv2.warpAffine(img, M_total, (w, h))
            warped_ones = cv2.warpAffine(ones, M_total, (w, h))
            masks[i] = (warped_ones > 0.5).astype(np.float32)

            print(f"Bild {i+1}: Winkel={angle:+.2f}°, "
                  f"Shift=({dx:+.2f},{dy:+.2f}), Score={score:.3f}")

        if progress_callback is not None:
            progress_callback(n, n, "Rotations-Alignment abgeschlossen")

        # Abgebrochene Eintraege entfernen
        keep = [k for k in range(n) if aligned[k] is not None]
        return [aligned[k] for k in keep], [masks[k] for k in keep]
