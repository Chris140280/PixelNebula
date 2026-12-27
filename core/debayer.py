"""
Debayer Module
Konvertiert Bayer-Pattern RAW-Daten zu RGB-Bildern

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
from typing import Optional, Tuple
import cv2


# Bayer Pattern Definitionen
# DiePatterns beschreiben die Anordnung der Farbfilter auf dem Sensor
BAYER_PATTERNS = {
    'RGGB': 0,  # Rot-Grün / Grün-Blau
    'BGGR': 1,  # Blau-Grün / Grün-Rot
    'GRBG': 2,  # Grün-Rot / Blau-Grün
    'GBRG': 3,  # Grün-Blau / Rot-Grün
}

# OpenCV Conversion Codes für Bayer -> RGB
CV_BAYER_CODES = {
    'RGGB': cv2.COLOR_BAYER_RG2RGB,
    'BGGR': cv2.COLOR_BAYER_BG2RGB,
    'GRBG': cv2.COLOR_BAYER_GR2RGB,
    'GBRG': cv2.COLOR_BAYER_GB2RGB,
    # VNG (Variable Number of Gradients) - höhere Qualität
    'RGGB_VNG': cv2.COLOR_BAYER_RG2RGB_VNG,
    'BGGR_VNG': cv2.COLOR_BAYER_BG2RGB_VNG,
    'GRBG_VNG': cv2.COLOR_BAYER_GR2RGB_VNG,
    'GBRG_VNG': cv2.COLOR_BAYER_GB2RGB_VNG,
    # Edge-Aware (beste Qualität, langsamer)
    'RGGB_EA': cv2.COLOR_BAYER_RG2RGB_EA,
    'BGGR_EA': cv2.COLOR_BAYER_BG2RGB_EA,
    'GRBG_EA': cv2.COLOR_BAYER_GR2RGB_EA,
    'GBRG_EA': cv2.COLOR_BAYER_GB2RGB_EA,
}


class Debayer:
    """Debayering von Bayer-Pattern Bildern"""

    @staticmethod
    def detect_pattern(metadata: dict) -> str:
        """
        Erkennt das Bayer-Pattern aus Metadaten

        Args:
            metadata: Metadaten dictionary

        Returns:
            Pattern-String (z.B. 'RGGB')
        """
        pattern = metadata.get('bayer_pattern', 'RGGB')

        # rawpy gibt Pattern als Zahlen-Array zurück, z.B. [[0,1],[1,2]]
        # 0=R, 1=G, 2=B
        if isinstance(pattern, str):
            # Versuche Pattern zu parsen
            pattern = pattern.upper()
            if pattern in BAYER_PATTERNS:
                return pattern

            # Parse rawpy Format
            if '[' in pattern:
                try:
                    import re
                    nums = re.findall(r'\d+', pattern)
                    if len(nums) >= 4:
                        # Map: 0=R, 1=G, 2=B
                        mapping = {'0': 'R', '1': 'G', '2': 'B'}
                        p = ''.join(mapping.get(n, 'G') for n in nums[:4])
                        if p in BAYER_PATTERNS:
                            return p
                except Exception:
                    pass

        # Default
        return 'RGGB'

    @staticmethod
    def debayer(bayer_image: np.ndarray,
                pattern: str = 'RGGB',
                method: str = 'vng') -> np.ndarray:
        """
        Konvertiert Bayer-Pattern zu RGB

        Args:
            bayer_image: 2D Bayer-Bild (H, W)
            pattern: Bayer-Pattern ('RGGB', 'BGGR', 'GRBG', 'GBRG')
            method: Debayering-Methode:
                   'basic' - Schnell (Bilinear)
                   'vng'   - Variable Number of Gradients (gut)
                   'ea'    - Edge-Aware (beste Qualität, langsam)

        Returns:
            RGB-Bild (H, W, 3)
        """
        pattern = pattern.upper()

        # Method Suffix
        suffix = ''
        if method == 'vng':
            suffix = '_VNG'
        elif method == 'ea':
            suffix = '_EA'

        code_key = pattern + suffix

        if code_key not in CV_BAYER_CODES:
            # Fallback zu basic
            code_key = pattern
            if code_key not in CV_BAYER_CODES:
                code_key = 'RGGB'

        code = CV_BAYER_CODES[code_key]

        # OpenCV erwartet uint8 oder uint16
        # Konvertiere float (0-1) zu uint16 für bessere Präzision
        if bayer_image.dtype == np.float32 or bayer_image.dtype == np.float64:
            img_uint16 = (np.clip(bayer_image, 0, 1) * 65535).astype(np.uint16)
            rgb = cv2.cvtColor(img_uint16, code)
            rgb = rgb.astype(np.float32) / 65535.0
        elif bayer_image.dtype == np.uint8:
            rgb = cv2.cvtColor(bayer_image, code)
            rgb = rgb.astype(np.float32) / 255.0
        else:
            rgb = cv2.cvtColor(bayer_image, code)
            rgb = rgb.astype(np.float32) / 65535.0

        return rgb

    @staticmethod
    def debayer_to_grayscale(bayer_image: np.ndarray,
                             pattern: str = 'RGGB',
                             method: str = 'average') -> np.ndarray:
        """
        Konvertiert Bayer zu Graustufen (für S/W Astrofotografie oder Mono-Kameras)

        Args:
            bayer_image: 2D Bayer-Bild
            pattern: Bayer-Pattern
            method: 'average' - Einfacher Durchschnitt
                    'debayer' - Erst debayern, dann zu Grau
                    'green'   - Nur grüne Pixel (höchste Auflösung)

        Returns:
            2D Graustufen-Bild
        """
        if method == 'green':
            # Nur die grünen Pixel extrahieren (2x überabgetastet)
            # RGGB: Grün ist an Position (0,1) und (1,0)
            pattern = pattern.upper()
            h, w = bayer_image.shape

            if pattern == 'RGGB' or pattern == 'GRBG':
                # Grün auf ungeraden Spalten in geraden Zeilen, etc.
                green = np.zeros((h // 2, w // 2), dtype=np.float32)
                if pattern == 'RGGB':
                    green = bayer_image[0::2, 1::2]  # Obere rechte Grün
                    green2 = bayer_image[1::2, 0::2]  # Untere linke Grün
                else:  # GRBG
                    green = bayer_image[0::2, 0::2]
                    green2 = bayer_image[1::2, 1::2]

                # Durchschnitt der beiden Grün-Kanäle
                result = (green + green2) / 2.0

                # Auf Originalgröße skalieren
                result = cv2.resize(result, (w, h), interpolation=cv2.INTER_CUBIC)
                return result

        elif method == 'debayer':
            rgb = Debayer.debayer(bayer_image, pattern)
            # Zu Graustufen konvertieren (Luminanz)
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            return gray

        else:  # average
            # Einfacher 2x2 Durchschnitt (reduziert Auflösung um Faktor 2)
            h, w = bayer_image.shape
            h2, w2 = h // 2 * 2, w // 2 * 2
            img = bayer_image[:h2, :w2]

            # Reshape zu 2x2 Blöcken und mitteln
            blocks = img.reshape(h2 // 2, 2, w2 // 2, 2)
            gray = blocks.mean(axis=(1, 3))

            # Auf Originalgröße skalieren
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_CUBIC)
            return gray

    @staticmethod
    def split_bayer_channels(bayer_image: np.ndarray,
                             pattern: str = 'RGGB') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split্ট Bayer-Bild in die 4 Einzelkanäle (R, G1, G2, B)
        Nützlich für Analyse und erweitertes Processing

        Args:
            bayer_image: 2D Bayer-Bild
            pattern: Bayer-Pattern

        Returns:
            Tuple (R, G1, G2, B) als 2D Arrays (jeweils halbe Auflösung)
        """
        pattern = pattern.upper()
        h, w = bayer_image.shape

        # Sicherstellen gerade Dimensionen
        h2, w2 = h // 2 * 2, w // 2 * 2
        img = bayer_image[:h2, :w2]

        if pattern == 'RGGB':
            r = img[0::2, 0::2]
            g1 = img[0::2, 1::2]
            g2 = img[1::2, 0::2]
            b = img[1::2, 1::2]
        elif pattern == 'BGGR':
            b = img[0::2, 0::2]
            g1 = img[0::2, 1::2]
            g2 = img[1::2, 0::2]
            r = img[1::2, 1::2]
        elif pattern == 'GRBG':
            g1 = img[0::2, 0::2]
            r = img[0::2, 1::2]
            b = img[1::2, 0::2]
            g2 = img[1::2, 1::2]
        else:  # GBRG
            g1 = img[0::2, 0::2]
            b = img[0::2, 1::2]
            r = img[1::2, 0::2]
            g2 = img[1::2, 1::2]

        return r, g1, g2, b

    @staticmethod
    def debayer_batch(images: list,
                      pattern: str = 'RGGB',
                      method: str = 'vng',
                      to_grayscale: bool = False) -> list:
        """
        Debayert eine Liste von Bildern

        Args:
            images: Liste von 2D Bayer-Bildern
            pattern: Bayer-Pattern
            method: Debayering-Methode
            to_grayscale: Zu Graustufen konvertieren statt RGB

        Returns:
            Liste der verarbeiteten Bilder
        """
        results = []
        for img in images:
            if to_grayscale:
                result = Debayer.debayer_to_grayscale(img, pattern)
            else:
                result = Debayer.debayer(img, pattern, method)
            results.append(result)
        return results
