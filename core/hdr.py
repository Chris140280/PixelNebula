"""
HDR Module
Erkennung und Verarbeitung von Belichtungsreihen (HDR Stacking)

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import re
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple


# Dateinamen-Muster für Belichtungszeiten (z.B. "_10s", "_120sec", "-30s", "_10s_0001")
_EXPOSURE_PATTERNS = [
    re.compile(r'[_\- ](\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)(?![a-zA-Z])', re.IGNORECASE),
    re.compile(r'[_\- ](\d+(?:\.\d+)?)ms(?![a-zA-Z])', re.IGNORECASE),
]


class HDRGrouper:
    """
    Gruppiert Frames nach Belichtungszeit und kombiniert die
    Gruppen-Stacks zu einem HDR-Bild.

    Kurze Belichtungen liefern die hellen Bildbereiche (Kerne, Sterne),
    lange Belichtungen die schwachen Nebelbereiche.
    """

    @staticmethod
    def get_exposure(metadata: Optional[dict],
                     filepath: str = "") -> Optional[float]:
        """
        Ermittelt die Belichtungszeit eines Frames in Sekunden.

        Quellen (in Reihenfolge):
        1. Metadaten: 'shutter' (RAW), 'exposure'/'exptime'
        2. FITS-Header: EXPTIME, EXPOSURE
        3. Dateiname: Muster wie "_30s", "-120sec"

        Returns:
            Belichtungszeit in Sekunden oder None
        """
        if metadata:
            for key in ('shutter', 'exposure', 'exptime', 'exposure_time'):
                value = metadata.get(key)
                if value:
                    try:
                        return float(value)
                    except (TypeError, ValueError):
                        pass

            header = metadata.get('header')
            if isinstance(header, dict):
                for key in ('EXPTIME', 'EXPOSURE', 'ONTIME', 'LIVETIME'):
                    if key in header:
                        try:
                            return float(header[key])
                        except (TypeError, ValueError):
                            pass

        # Dateiname parsen
        if filepath:
            name = Path(filepath).stem
            for pattern in _EXPOSURE_PATTERNS:
                match = pattern.search(name)
                if match:
                    value = float(match.group(1))
                    if 'ms' in match.group(0).lower():
                        value /= 1000.0
                    return value

        return None

    @staticmethod
    def group_frames(metadatas: List[dict],
                     filepaths: List[str],
                     tolerance: float = 0.05) -> Dict[float, List[int]]:
        """
        Gruppiert Frame-Indizes nach Belichtungszeit.

        Args:
            metadatas: Metadaten pro Frame
            filepaths: Dateipfade pro Frame
            tolerance: Relative Toleranz für Gruppierung (5% = 0.05)

        Returns:
            Dictionary {belichtungszeit: [frame-indizes]}
        """
        groups: Dict[float, List[int]] = {}

        for i, (meta, fp) in enumerate(zip(metadatas, filepaths)):
            exposure = HDRGrouper.get_exposure(meta, fp)
            if exposure is None or exposure <= 0:
                exposure = 0.0  # Unbekannt -> eigene Gruppe

            # Passende Gruppe suchen (innerhalb Toleranz)
            matched = None
            for existing in groups:
                if existing == 0.0 and exposure == 0.0:
                    matched = existing
                    break
                if existing > 0 and exposure > 0:
                    if abs(existing - exposure) / existing <= tolerance:
                        matched = existing
                        break

            if matched is None:
                groups[exposure] = [i]
            else:
                groups[matched].append(i)

        return groups

    @staticmethod
    def merge_stacks(stacks: Dict[float, np.ndarray],
                     saturation: float = 0.95) -> np.ndarray:
        """
        Kombiniert Gruppen-Stacks zu einem HDR-Bild.

        Pro Pixel wird die Belichtungsreihe gewählt, die dort am besten
        funktioniert: gesättigte Pixel kurzer Belichtungen werden durch
        längere Belichtungen ersetzt (und umgekehrt).

        Args:
            stacks: Dictionary {belichtungszeit: gestacktes Bild}
            saturation: Sättigungsschwelle relativ zum Maximalwert (0-1)

        Returns:
            Kombiniertes HDR-Bild (auf längste Belichtung normiert)
        """
        if not stacks:
            raise ValueError("Keine Stacks zum Kombinieren")

        exposures = sorted(stacks.keys())
        exposures = [e for e in exposures if e > 0] or exposures

        if len(exposures) == 1:
            return stacks[exposures[0]].astype(np.float32)

        # Referenz: längste Belichtung
        ref_exposure = max(exposures)
        ref_stack = stacks[ref_exposure].astype(np.float32)
        ref_max = float(ref_stack.max())
        if ref_max < 1e-10:
            ref_max = 1.0

        # Akkumulatoren (auf Referenz-Belichtung normiert)
        total = np.zeros_like(ref_stack, dtype=np.float64)
        weights = np.zeros_like(ref_stack, dtype=np.float64)

        for exposure in exposures:
            stack = stacks[exposure].astype(np.float32)
            if stack.shape != ref_stack.shape:
                continue

            # Auf Referenz-Belichtung normieren
            scale = ref_exposure / exposure
            normalized = stack * scale

            stack_max = float(stack.max())
            if stack_max < 1e-10:
                stack_max = 1.0

            # Gewicht: längere Belichtung = besseres SNR, außer gesättigt
            weight = np.full(stack.shape, exposure / ref_exposure, dtype=np.float64)

            # Gesättigte Pixel dieser Belichtung ausblenden
            saturated = stack >= saturation * stack_max
            weight[saturated] = 0.0

            # Sehr rauscharme Bereiche kurzer Belichtungen abschwächen
            # (kurze Belichtungen haben relativ mehr Rauschen im Dunkeln)
            background = float(np.median(stack))
            faint = normalized < (background * scale * 2.0)
            weight[faint] *= (exposure / ref_exposure) ** 2

            total += normalized * weight
            weights += weight

        result = np.zeros_like(ref_stack, dtype=np.float64)
        valid = weights > 1e-10
        result[valid] = total[valid] / weights[valid]

        # Ungültige Pixel aus Referenz stacken
        result[~valid] = ref_stack[~valid]

        return result.astype(np.float32)
