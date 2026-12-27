"""
RAW Loader Module
Lädt Kamera-RAW-Formate (CR2, NEF, ARW, DNG, etc.) via rawpy

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List

try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False


# Bekannte RAW-Endungen
RAW_EXTENSIONS = {
    '.cr2', '.cr3', '.crw',           # Canon
    '.nef', '.nrw',                    # Nikon
    '.arw', '.srf', '.sr2',           # Sony
    '.dng',                            # Adobe/Universal
    '.orf',                            # Olympus
    '.rw2',                            # Panasonic
    '.pef', '.ptx',                    # Pentax
    '.raf',                            # Fuji
    '.x3f',                            # Sigma
    '.erf',                            # Epson
    '.kdc', '.dcr',                    # Kodak
    '.mrw',                            # Minolta
    '.mos',                            # Leaf
    '.iiq',                            # Phase One
    '.3fr',                            # Hasselblad
    '.r3d',                            # RED
}


class RawLoader:
    """Lädt RAW-Dateien von Digitalkameras"""

    @staticmethod
    def is_raw_file(filepath: str) -> bool:
        """Prüft ob eine Datei ein RAW-Format ist"""
        return Path(filepath).suffix.lower() in RAW_EXTENSIONS

    @staticmethod
    def get_raw_extensions() -> set:
        """Gibt alle unterstützten RAW-Endungen zurück"""
        return RAW_EXTENSIONS.copy()

    @staticmethod
    def load_raw(filepath: str,
                 use_camera_wb: bool = True,
                 use_auto_wb: bool = False,
                 output_bps: int = 16,
                 no_auto_bright: bool = True,
                 half_size: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Lädt eine RAW-Datei

        Args:
            filepath: Pfad zur RAW-Datei
            use_camera_wb: Kamera White Balance verwenden
            use_auto_wb: Auto White Balance verwenden
            output_bps: Output Bits per Sample (8 oder 16)
            no_auto_bright: Keine automatische Helligkeit
            half_size: Halbierte Größe (schneller, für Vorschau)

        Returns:
            Tuple von (Bild-Array, Metadaten)
            Bei Bayer-Pattern: 2D Array (noch nicht debayert)
            Bei Foveon/Linear: 3D Array (H, W, 3)
        """
        if not RAWPY_AVAILABLE:
            raise ImportError(
                "rawpy ist nicht installiert. "
                "RAW-Support nicht verfügbar. "
                "Installation: pip install rawpy"
            )

        filepath = Path(filepath)

        with rawpy.imread(str(filepath)) as raw:
            # Metadaten sammeln
            metadata = {
                'format': filepath.suffix.upper().replace('.', ''),
                'camera_make': getattr(raw, 'camera_make', 'Unknown'),
                'camera_model': getattr(raw, 'camera_model', 'Unknown'),
                'iso': getattr(raw, 'iso_speed', 0),
                'shutter': getattr(raw, 'shutter_speed', 0),
                'aperture': getattr(raw, 'aperture', 0),
                'focal_length': getattr(raw, 'focal_len', 0),
                'timestamp': getattr(raw, 'timestamp', 0),
                'raw_pattern': str(raw.raw_pattern) if hasattr(raw, 'raw_pattern') else None,
                'is_bayer': hasattr(raw, 'raw_pattern'),
                'color_desc': raw.color_desc if hasattr(raw, 'color_desc') else None,
                'raw_width': raw.raw_width if hasattr(raw, 'raw_width') else 0,
                'raw_height': raw.raw_height if hasattr(raw, 'raw_height') else 0,
            }

            # Prüfe ob Bayer-Pattern
            is_bayer = hasattr(raw, 'raw_pattern') and raw.raw_pattern is not None

            if is_bayer:
                # Raw Bayer-Daten (noch nicht debayert) - für astrofotografie oft besser
                # da man selbst debayern kann
                raw_image = raw.raw_image_visible.copy()

                # Normalisiere
                max_val = raw.white_level if hasattr(raw, 'white_level') else 65535
                black_val = raw.black_level_per_channel[0] if hasattr(raw, 'black_level_per_channel') else 0

                data = raw_image.astype(np.float32)
                data = (data - black_val) / (max_val - black_val)
                data = np.clip(data, 0, 1)

                metadata['bayer_pattern'] = str(raw.raw_pattern)
                metadata['white_level'] = max_val
                metadata['black_level'] = black_val
                metadata['data_type'] = 'bayer'

            else:
                # Schon interpoliertes RGB Bild
                rgb = raw.postprocess(
                    use_camera_wb=use_camera_wb,
                    use_auto_wb=use_auto_wb,
                    output_bps=output_bps,
                    no_auto_bright=no_auto_bright,
                    half_size=half_size,
                )

                data = rgb.astype(np.float32)
                if output_bps == 16:
                    data = data / 65535.0
                else:
                    data = data / 255.0

                metadata['data_type'] = 'rgb'

            metadata['shape'] = data.shape
            metadata['dtype'] = str(data.dtype)

            return data, metadata

    @staticmethod
    def load_raw_bayer(filepath: str) -> Tuple[np.ndarray, dict]:
        """
        Lädt RAW-Datei und gibt das rohe Bayer-Pattern zurück
        (für spätere Debayering und Kalibrierung)

        Args:
            filepath: Pfad zur RAW-Datei

        Returns:
            Tuple von (Bayer-Array 2D, Metadaten mit Pattern-Info)
        """
        if not RAWPY_AVAILABLE:
            raise ImportError("rawpy nicht installiert")

        with rawpy.imread(str(filepath)) as raw:
            # Raw Bayer Daten
            bayer = raw.raw_image_visible.copy().astype(np.float32)

            # Black Level subtrahieren
            black = 0
            if hasattr(raw, 'black_level_per_channel') and len(raw.black_level_per_channel) > 0:
                black = raw.black_level_per_channel[0]

            white = raw.white_level if hasattr(raw, 'white_level') else 65535

            bayer = (bayer - black) / (white - black)
            bayer = np.clip(bayer, 0, 1)

            metadata = {
                'format': Path(filepath).suffix.upper().replace('.', ''),
                'camera_make': getattr(raw, 'camera_make', 'Unknown'),
                'camera_model': getattr(raw, 'camera_model', 'Unknown'),
                'bayer_pattern': str(raw.raw_pattern) if hasattr(raw, 'raw_pattern') else 'RGGB',
                'white_level': white,
                'black_level': black,
                'iso': getattr(raw, 'iso_speed', 0),
                'shutter': getattr(raw, 'shutter_speed', 0),
                'data_type': 'bayer_raw',
                'shape': bayer.shape,
            }

            return bayer, metadata

    @staticmethod
    def load_multiple_raw(filepaths: List[str],
                          bayer_only: bool = True) -> List[Tuple[np.ndarray, dict, str]]:
        """
        Lädt mehrere RAW-Dateien

        Args:
            filepaths: Liste von Dateipfaden
            bayer_only: Nur Bayer-Daten laden (empfohlen für Stacking)

        Returns:
            Liste von (Bild, Metadaten, Pfad)
        """
        images = []
        for fp in filepaths:
            try:
                if bayer_only:
                    data, meta = RawLoader.load_raw_bayer(fp)
                else:
                    data, meta = RawLoader.load_raw(fp)
                images.append((data, meta, str(fp)))
            except Exception as e:
                print(f"Fehler bei RAW {fp}: {e}")
        return images
