"""
Stacking Module
Verschiedene Stacking-Algorithmen für Astrofotografie

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
from typing import List, Literal, Optional
import cv2
import warnings


StackingMethod = Literal['mean', 'median', 'sum', 'sigma_clip', 'winsorized_sigma_clip']


class Stacker:
    """Verschiedene Stacking-Methoden"""

    @staticmethod
    def _stack_array(images: List[np.ndarray],
                     masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Stapelt Bilder zu einem 3D-float32-Array. Wenn Masken übergeben
        werden, werden ungültige Pixel (Maske == 0, z. B. Warp-Ränder)
        auf NaN gesetzt, damit sie in der Statistik nicht mitzählen.
        """
        stack = np.stack(images, axis=0).astype(np.float32)
        if masks is not None:
            if len(masks) != len(images):
                raise ValueError("Anzahl Masken muss Anzahl Bilder entsprechen")
            valid = np.stack(masks, axis=0) > 0.5
            stack[~valid] = np.nan
        return stack

    @staticmethod
    def stack_mean(images: List[np.ndarray],
                   masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Mean Stacking - Durchschnitt aller Bilder
        Gut für Rauschreduzierung

        Args:
            images: Liste von Bildern (gleiche Form)
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        stack = Stacker._stack_array(images, masks)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            result = np.nanmean(stack, axis=0)

        return np.nan_to_num(result, nan=0.0)

    @staticmethod
    def stack_median(images: List[np.ndarray],
                     masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Median Stacking - Robust gegen Ausreißer
        Gut gegen Satelliten, Flugzeuge, kosmische Strahlung

        Args:
            images: Liste von Bildern
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        stack = Stacker._stack_array(images, masks)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            result = np.nanmedian(stack, axis=0)

        return np.nan_to_num(result, nan=0.0)

    @staticmethod
    def stack_sum(images: List[np.ndarray],
                  masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Sum Stacking - Addition aller Bilder
        Maximale Signalverstärkung

        Args:
            images: Liste von Bildern
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        stack = Stacker._stack_array(images, masks)
        result = np.nansum(stack, axis=0)

        return result

    @staticmethod
    def stack_sigma_clip(images: List[np.ndarray],
                         sigma: float = 2.0,
                         max_iterations: int = 5,
                         masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Sigma Clipping Stacking - Entfernt Ausreißer basierend auf Standardabweichung
        Beste Methode für hochwertige Ergebnisse

        Args:
            images: Liste von Bildern
            sigma: Anzahl der Standardabweichungen für Clipping
            max_iterations: Maximale Anzahl Iterationen
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        stack = Stacker._stack_array(images, masks)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            # Initiale Statistik
            mean = np.nanmean(stack, axis=0)
            std = np.nanstd(stack, axis=0)

            for _ in range(max_iterations):
                # Maske für Ausreißer
                lower = mean - sigma * std
                upper = mean + sigma * std

                # Clippen (NaN bleibt NaN)
                clipped = np.clip(stack, lower, upper)

                # Neue Statistik nur mit nicht-geclippten Werten berechnen
                # (vereinfacht: nutze geclippte Werte)
                new_mean = np.nanmean(clipped, axis=0)
                new_std = np.nanstd(clipped, axis=0)

                # Konvergenz prüfen
                if np.allclose(mean, new_mean, rtol=1e-5, equal_nan=True):
                    break

                mean = new_mean
                std = new_std

        return np.nan_to_num(mean, nan=0.0)

    @staticmethod
    def stack_winsorized_sigma_clip(images: List[np.ndarray],
                                    sigma: float = 2.0,
                                    max_iterations: int = 5,
                                    masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Winsorized Sigma Clipping - robuste Variante des Sigma-Clippings.

        Werte werden zuerst auf robuste Grenzen (Median +/- sigma * MAD)
        winsorisiert (begrenzt statt verworfen), daraus werden Mittelwert
        und Standardabweichung geschätzt und Ausreißer verworfen.
        Deutlich stabiler als klassisches Sigma-Clipping bei wenigen Frames
        und bei starken Ausreißern (Satelliten, kosmische Strahlung).

        Args:
            images: Liste von Bildern
            sigma: Anzahl der Standardabweichungen für Clipping
            max_iterations: Maximale Anzahl Iterationen
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        stack = Stacker._stack_array(images, masks)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            # Robuste initiale Statistik (Median + MAD)
            median = np.nanmedian(stack, axis=0)
            mad = np.nanmedian(np.abs(stack - median), axis=0)
            robust_std = 1.4826 * mad
            robust_std = np.where(robust_std > 1e-10, robust_std, 1e-10)

            lower = median - sigma * robust_std
            upper = median + sigma * robust_std

            mean = median
            for _ in range(max_iterations):
                # Winsorisieren: Werte auf die Grenzen begrenzen
                winsorized = np.clip(stack, lower, upper)

                new_mean = np.nanmean(winsorized, axis=0)
                new_std = np.nanstd(winsorized, axis=0)
                new_std = np.where(new_std > 1e-10, new_std, 1e-10)

                new_lower = new_mean - sigma * new_std
                new_upper = new_mean + sigma * new_std

                if np.allclose(mean, new_mean, rtol=1e-5, equal_nan=True):
                    mean = new_mean
                    lower, upper = new_lower, new_upper
                    break

                mean = new_mean
                lower, upper = new_lower, new_upper

            # Finale Ablehnung: nur Werte innerhalb der Grenzen mitteln
            mask = (stack >= lower) & (stack <= upper)
            count = np.sum(mask, axis=0)
            safe_count = np.maximum(count, 1)
            values = np.where(mask, stack, 0.0)
            result = np.sum(values, axis=0) / safe_count

            # Pixel ohne gültige Werte: Median verwenden
            result = np.where(count > 0, result, median)

        return np.nan_to_num(result, nan=0.0).astype(np.float32)

    @staticmethod
    def stack_weighted(images: List[np.ndarray],
                       weights: Optional[List[float]] = None,
                       masks: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Gewichtetes Stacking

        Args:
            images: Liste von Bildern
            weights: Liste von Gewichten (default: gleichverteilt)
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)

        Returns:
            Gestacktes Bild
        """
        if not images:
            raise ValueError("Keine Bilder zum Stacken")

        if weights is None:
            weights = [1.0] * len(images)

        if len(weights) != len(images):
            raise ValueError("Anzahl Gewichte muss Anzahl Bilder entsprechen")

        # Normalisiere Gewichte
        weights = np.array(weights, dtype=np.float32)
        weights = weights / weights.sum()

        stack = np.stack(images, axis=0).astype(np.float32)

        if masks is not None:
            # Pro Pixel nur über gültige Frames mitteln
            valid = np.stack(masks, axis=0) > 0.5
            w = weights.reshape((len(weights),) + (1,) * (stack.ndim - 1))
            w_eff = w * valid
            denom = w_eff.sum(axis=0)
            denom = np.where(denom > 0, denom, 1.0)
            result = np.sum(np.where(valid, stack, 0.0) * w_eff, axis=0) / denom
            return result.astype(np.float32)

        # Gewichtete Summe
        result = np.zeros_like(stack[0])
        for i, w in enumerate(weights):
            result += stack[i] * w

        return result

    @staticmethod
    def stack(method: StackingMethod,
              images: List[np.ndarray],
              masks: Optional[List[np.ndarray]] = None,
              **kwargs) -> np.ndarray:
        """
        Hauptfunktion für Stacking

        Args:
            method: Stacking-Methode ('mean', 'median', 'sum', 'sigma_clip')
            images: Liste von Bildern
            masks: Optionale Gültigkeitsmasken (1 = gültig, 0 = ignorieren)
            **kwargs: Zusätzliche Parameter für die Methode

        Returns:
            Gestacktes Bild
        """
        if method == 'mean':
            return Stacker.stack_mean(images, masks=masks)
        elif method == 'median':
            return Stacker.stack_median(images, masks=masks)
        elif method == 'sum':
            return Stacker.stack_sum(images, masks=masks)
        elif method == 'sigma_clip':
            return Stacker.stack_sigma_clip(images, masks=masks, **kwargs)
        elif method == 'winsorized_sigma_clip':
            return Stacker.stack_winsorized_sigma_clip(images, masks=masks, **kwargs)
        else:
            raise ValueError(f"Unbekannte Stacking-Methode: {method}")

    @staticmethod
    def subtract_background_pedestal(image: np.ndarray,
                                     percentile: float = 25.0) -> np.ndarray:
        """
        Zieht den Himmelshintergrund als konstantes Pedestal ab.

        Pro Kanal wird ein robuster niedriger Percentile als Himmelssniveau
        geschätzt und subtrahiert. Dadurch liegt der Himmel nach der
        Normalisierung bei ~0 (schwarz) statt als Grauschleier im Bild.
        Negative Werte bleiben erhalten (werden erst beim Stretch geclippt).

        Args:
            image: Bild (2D oder RGB)
            percentile: Percentile (0-50), das als Himmelssniveau gilt

        Returns:
            Bild ohne Hintergrund-Pedestal (float32)
        """
        img = image.astype(np.float32).copy()
        percentile = float(np.clip(percentile, 0.0, 50.0))

        if len(img.shape) == 3:
            for c in range(img.shape[2]):
                bg = float(np.percentile(img[:, :, c], percentile))
                img[:, :, c] -= bg
        else:
            bg = float(np.percentile(img, percentile))
            img -= bg

        return img

    @staticmethod
    def stretch_astro(image: np.ndarray,
                      black_percentile: float = 25.0,
                      white_percentile: float = 99.9,
                      stretch_factor: float = 10.0) -> np.ndarray:
        """
        Astro-tauglicher Stretch auf 0-1: schwarzer Himmel, sichtbare
        schwache Nebel, komprimierte Lichter.

        - Schwarzpunkt = niedriger Percentile pro Kanal (Himmelssniveau)
          -> Himmel wird schwarz, gleichzeitig Hintergrund-Neutralisierung
        - Weißpunkt = sehr hoher Percentile (99.9 default), damit er bei
          himmel-dominierten Bildern nicht noch im Himmel landet
        - Arcsinh-Kurve: hebt schwache Signale an, komprimiert helle
          (Kern clippt nicht als große weiße Fläche)

        Args:
            image: Bild (2D oder RGB), beliebige Skala
            black_percentile: Percentile für den Schwarzpunkt (Himmel)
            white_percentile: Percentile für den Weißpunkt
            stretch_factor: Arcsinh-Stärke (höher = schwächere Signale stärker angehoben)

        Returns:
            Gestretchtes Bild (float32, 0-1)
        """
        img = image.astype(np.float32).copy()

        def stretch_channel(ch: np.ndarray) -> np.ndarray:
            black = float(np.percentile(ch, black_percentile))
            white = float(np.percentile(ch, white_percentile))
            x = np.clip(ch - black, 0.0, None)
            range_ = max(white - black, 1e-10)
            x = x / range_  # Weißpunkt -> 1.0
            y = np.arcsinh(x * stretch_factor) / np.arcsinh(stretch_factor)
            return np.clip(y, 0.0, 1.0)

        if len(img.shape) == 3:
            for c in range(img.shape[2]):
                img[:, :, c] = stretch_channel(img[:, :, c])
        else:
            img = stretch_channel(img)

        return img.astype(np.float32)

    @staticmethod
    def normalize_result(image: np.ndarray,
                         method: str = 'minmax') -> np.ndarray:
        """
        Normalisiert das Ergebnis auf 0-1

        Args:
            image: Eingangsbild
            method: 'minmax' oder 'percentile'

        Returns:
            Normalisiertes Bild
        """
        img = image.copy().astype(np.float32)

        if method == 'minmax':
            img_min = img.min()
            img_max = img.max()
            if img_max - img_min > 1e-10:
                img = (img - img_min) / (img_max - img_min)

        elif method == 'percentile':
            p_low, p_high = np.percentile(img, (0.5, 99.5))
            img = np.clip((img - p_low) / (p_high - p_low + 1e-10), 0, 1)

        return img

    @staticmethod
    def apply_stretch(image: np.ndarray,
                      black_point: float = 0.0,
                      white_point: float = 1.0,
                      gamma: float = 1.0) -> np.ndarray:
        """
        Wendet Stretching auf das Bild an (für bessere Sichtbarkeit)

        Args:
            image: Eingangsbild (0-1)
            black_point: Schwarzpunkt (0-1)
            white_point: Weißpunkt (0-1)
            gamma: Gamma-Korrektur

        Returns:
            Gestretchtes Bild
        """
        img = image.copy()

        # Levels adjustment
        img = np.clip((img - black_point) / (white_point - black_point + 1e-10), 0, 1)

        # Gamma
        if gamma != 1.0:
            img = np.power(img, 1.0 / gamma)

        return img
