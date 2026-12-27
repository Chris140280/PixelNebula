"""
Calibration Module
Dark-, Flat- und Bias-Frame Kalibrierung für Astrofotografie

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Callable
import cv2

from .image_loader import ImageLoader
from .stacking import Stacker


class CalibrationFrame:
    """Repräsentiert einen Kalibrierungsframe (Dark, Flat oder Bias)"""

    def __init__(self, frame_type: str, data: np.ndarray, metadata: dict = None):
        self.frame_type = frame_type  # 'dark', 'flat', 'bias'
        self.data = data
        self.metadata = metadata or {}

    @property
    def shape(self):
        return self.data.shape


class Calibrator:
    """
    Führt Bildkalibrierung durch:
    1. Bias Subtraction (Auslese-Rauschen)
    2. Dark Subtraction (thermisches Rauschen)
    3. Flat Division (Vignettierung, Staub)
    """

    def __init__(self):
        self.master_bias: Optional[np.ndarray] = None
        self.master_dark: Optional[np.ndarray] = None
        self.master_flat: Optional[np.ndarray] = None

        self.bias_frames: List[np.ndarray] = []
        self.dark_frames: List[np.ndarray] = []
        self.flat_frames: List[np.ndarray] = []

    def add_bias_frames(self, frames: List[np.ndarray]):
        """Fügt Bias-Frames hinzu"""
        self.bias_frames.extend(frames)

    def add_dark_frames(self, frames: List[np.ndarray]):
        """Fügt Dark-Frames hinzu"""
        self.dark_frames.extend(frames)

    def add_flat_frames(self, frames: List[np.ndarray]):
        """Fügt Flat-Frames hinzu"""
        self.flat_frames.extend(frames)

    def load_bias_frames(self, filepaths: List[str]) -> int:
        """Lädt Bias-Frames von Dateien"""
        count = 0
        for fp in filepaths:
            try:
                data, _ = ImageLoader.load_image(fp)
                self.bias_frames.append(data)
                count += 1
            except Exception as e:
                print(f"Fehler bei Bias {fp}: {e}")
        return count

    def load_dark_frames(self, filepaths: List[str]) -> int:
        """Lädt Dark-Frames von Dateien"""
        count = 0
        for fp in filepaths:
            try:
                data, _ = ImageLoader.load_image(fp)
                self.dark_frames.append(data)
                count += 1
            except Exception as e:
                print(f"Fehler bei Dark {fp}: {e}")
        return count

    def load_flat_frames(self, filepaths: List[str]) -> int:
        """Lädt Flat-Frames von Dateien"""
        count = 0
        for fp in filepaths:
            try:
                data, _ = ImageLoader.load_image(fp)
                self.flat_frames.append(data)
                count += 1
            except Exception as e:
                print(f"Fehler bei Flat {fp}: {e}")
        return count

    def create_master_bias(self, method: str = 'median') -> Optional[np.ndarray]:
        """
        Erstellt Master-Bias aus den geladenen Bias-Frames

        Args:
            method: Stacking-Methode ('median' empfohlen für Bias)

        Returns:
            Master-Bias oder None
        """
        if not self.bias_frames:
            return None

        print(f"Erstelle Master-Bias aus {len(self.bias_frames)} Frames...")
        self.master_bias = Stacker.stack(method, self.bias_frames)
        return self.master_bias

    def create_master_dark(self,
                           method: str = 'median',
                           subtract_bias: bool = True) -> Optional[np.ndarray]:
        """
        Erstellt Master-Dark aus den geladenen Dark-Frames

        Args:
            method: Stacking-Methode
            subtract_bias: Ob Master-Bias abgezogen werden soll

        Returns:
            Master-Dark oder None
        """
        if not self.dark_frames:
            return None

        print(f"Erstelle Master-Dark aus {len(self.dark_frames)} Frames...")

        darks = self.dark_frames

        # Bias von Dark-Frames abziehen falls vorhanden
        if subtract_bias and self.master_bias is not None:
            darks = [d - self.master_bias for d in darks]

        self.master_dark = Stacker.stack(method, darks)
        return self.master_dark

    def create_master_flat(self,
                           method: str = 'median',
                           subtract_bias: bool = True,
                           subtract_dark: bool = True,
                           normalize: bool = True) -> Optional[np.ndarray]:
        """
        Erstellt Master-Flat aus den geladenen Flat-Frames

        Args:
            method: Stacking-Methode
            subtract_bias: Ob Master-Bias abgezogen werden soll
            subtract_dark: Ob Master-Dark abgezogen werden soll
            normalize: Ob das Flat normalisiert werden soll (auf 1.0)

        Returns:
            Master-Flat oder None
        """
        if not self.flat_frames:
            return None

        print(f"Erstelle Master-Flat aus {len(self.flat_frames)} Frames...")

        flats = self.flat_frames.copy()

        # Kalibriere Flat-Frames
        processed = []
        for flat in flats:
            f = flat.copy()

            if subtract_bias and self.master_bias is not None:
                f = f - self.master_bias

            if subtract_dark and self.master_dark is not None:
                f = f - self.master_dark

            processed.append(f)

        master = Stacker.stack(method, processed)

        # Normalisiere auf 1.0 (Flat ist ein Multiplikator)
        if normalize:
            mean_val = np.mean(master)
            if mean_val > 1e-10:
                master = master / mean_val

        # Werte unter 0 auf kleinen positiven Wert setzen (Division!) 
        master = np.clip(master, 0.1, None)

        self.master_flat = master
        return self.master_flat

    def calibrate_image(self,
                        image: np.ndarray,
                        subtract_bias: bool = True,
                        subtract_dark: bool = True,
                        divide_flat: bool = True) -> np.ndarray:
        """
        Kalibriert ein einzelnes Light-Frame

        Args:
            image: Das zu kalibrierende Bild
            subtract_bias: Master-Bias abziehen
            subtract_dark: Master-Dark abziehen
            divide_flat: Durch Master-Flat teilen

        Returns:
            Kalibriertes Bild
        """
        result = image.copy().astype(np.float32)

        # 1. Bias subtrahieren
        if subtract_bias and self.master_bias is not None:
            result = result - self.master_bias

        # 2. Dark subtrahieren
        if subtract_dark and self.master_dark is not None:
            result = result - self.master_dark

        # 3. Flat dividieren
        if divide_flat and self.master_flat is not None:
            # Vermeide Division durch 0
            flat_safe = np.where(self.master_flat > 0.01, self.master_flat, 1.0)
            result = result / flat_safe

        return result

    def calibrate_batch(self,
                        images: List[np.ndarray],
                        progress_callback: Optional[Callable[[int, int, str], None]] = None
                        ) -> List[np.ndarray]:
        """
        Kalibriert eine Liste von Bildern

        Args:
            images: Liste der Light-Frames
            progress_callback: Callback für Fortschritt

        Returns:
            Liste kalibrierter Bilder
        """
        calibrated = []
        total = len(images)

        for i, img in enumerate(images):
            if progress_callback:
                progress_callback(i, total, f"Kalibriere Bild {i+1}/{total}...")

            cal = self.calibrate_image(img)
            calibrated.append(cal)

        if progress_callback:
            progress_callback(total, total, "Kalibrierung abgeschlossen")

        return calibrated

    def auto_create_masters(self) -> dict:
        """
        Erstellt automatisch alle Master-Frames in sinnvoller Reihenfolge

        Returns:
            Dictionary mit den erstellten Mastern
        """
        result = {
            'bias': None,
            'dark': None,
            'flat': None
        }

        # 1. Master Bias
        if self.bias_frames:
            result['bias'] = self.create_master_bias()

        # 2. Master Dark (mit Bias-Subtraktion)
        if self.dark_frames:
            result['dark'] = self.create_master_dark(
                subtract_bias=self.master_bias is not None
            )

        # 3. Master Flat (mit Bias und Dark)
        if self.flat_frames:
            result['flat'] = self.create_master_flat(
                subtract_bias=self.master_bias is not None,
                subtract_dark=self.master_dark is not None
            )

        return result

    def get_status(self) -> dict:
        """Gibt den aktuellen Status zurück"""
        return {
            'bias_frames': len(self.bias_frames),
            'dark_frames': len(self.dark_frames),
            'flat_frames': len(self.flat_frames),
            'has_master_bias': self.master_bias is not None,
            'has_master_dark': self.master_dark is not None,
            'has_master_flat': self.master_flat is not None,
        }

    def clear(self):
        """Löscht alle Kalibrierungsdaten"""
        self.master_bias = None
        self.master_dark = None
        self.master_flat = None
        self.bias_frames = []
        self.dark_frames = []
        self.flat_frames = []

    def save_master(self, frame_type: str, filepath: str) -> bool:
        """
        Speichert einen Master-Frame

        Args:
            frame_type: 'bias', 'dark' oder 'flat'
            filepath: Zielpfad
        """
        data = None
        if frame_type == 'bias':
            data = self.master_bias
        elif frame_type == 'dark':
            data = self.master_dark
        elif frame_type == 'flat':
            data = self.master_flat

        if data is None:
            return False

        return ImageLoader.save_image(data, filepath, format='tiff')

    def load_master(self, frame_type: str, filepath: str) -> bool:
        """
        Lädt einen Master-Frame

        Args:
            frame_type: 'bias', 'dark' oder 'flat'
            filepath: Quellpfad
        """
        try:
            data, _ = ImageLoader.load_image(filepath)

            if frame_type == 'bias':
                self.master_bias = data
            elif frame_type == 'dark':
                self.master_dark = data
            elif frame_type == 'flat':
                self.master_flat = data
            else:
                return False

            return True
        except Exception as e:
            print(f"Fehler beim Laden des Masters: {e}")
            return False
