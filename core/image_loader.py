"""
Image Loader Module
Lädt verschiedene Bildformate für die Astrofotografie-Verarbeitung

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import cv2

try:
    from astropy.io import fits
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False

from PIL import Image


class ImageLoader:
    """Lädt Bilder in verschiedenen Formaten"""

    SUPPORTED_EXTENSIONS = {'.fits', '.fit', '.fts', '.tiff', '.tif', '.png', '.jpg', '.jpeg', '.bmp'}

    @staticmethod
    def load_image(filepath: str, preserve_color: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Lädt ein Bild und gibt es als NumPy Array zurück

        Args:
            filepath: Pfad zur Bilddatei
            preserve_color: Bei True werden RGB-Bilder als (H, W, 3) float32
                0..1 zurückgegeben statt zu Graustufen gemittelt

        Returns:
            Tuple von (Bild-Array, Metadaten)
        """
        filepath = Path(filepath)
        ext = filepath.suffix.lower()

        if ext in {'.fits', '.fit', '.fts'}:
            return ImageLoader._load_fits(filepath, preserve_color=preserve_color)
        elif ext in {'.tiff', '.tif'}:
            return ImageLoader._load_tiff(filepath, preserve_color=preserve_color)
        else:
            return ImageLoader._load_standard(filepath, preserve_color=preserve_color)

    @staticmethod
    def _normalize_color(data: np.ndarray, orig_dtype) -> np.ndarray:
        """
        Normalisiert Farbdaten auf 0..1: ganzzahlige Datentypen über ihren
        Wertebereich, Fließkomma-Daten über das Maximum (falls > 1).
        """
        if np.issubdtype(orig_dtype, np.integer):
            info = np.iinfo(orig_dtype)
            if info.max > 0:
                return (data / float(info.max)).astype(np.float32)
        max_val = float(data.max()) if data.size else 0.0
        if max_val > 1.0:
            data = data / max_val
        return data.astype(np.float32)

    @staticmethod
    def _load_fits(filepath: Path, preserve_color: bool = False) -> Tuple[np.ndarray, dict]:
        """Lädt FITS-Dateien"""
        if not ASTROPY_AVAILABLE:
            raise ImportError("astropy ist nicht installiert. FITS-Support nicht verfügbar.")

        with fits.open(filepath) as hdul:
            # Suche das erste HDU mit Daten
            data = None
            header = None
            for hdu in hdul:
                if hdu.data is not None:
                    data = hdu.data
                    header = hdu.header
                    break

            if data is None:
                raise ValueError(f"Keine Bilddaten in {filepath} gefunden")

            orig_dtype = data.dtype
            # Konvertiere zu float32 und normalisiere
            data = np.array(data, dtype=np.float32)

            # Falls 3D (z.B. RGB), nehme ersten Kanal oder konvertiere
            if len(data.shape) == 3:
                if preserve_color:
                    # (3,H,W) oder (H,W,3) als RGB interpretieren
                    if data.shape[-1] == 3:
                        pass  # bereits (H,W,3)
                    elif data.shape[0] == 3:
                        data = np.transpose(data, (1, 2, 0))
                    else:
                        data = data[:, :, 0]
                    data = ImageLoader._normalize_color(data, orig_dtype)
                else:
                    data = data[0] if data.shape[0] < data.shape[-1] else data[:, :, 0]

            metadata = {
                'format': 'FITS',
                'header': dict(header) if header else {},
                'shape': data.shape,
                'dtype': str(data.dtype)
            }

            return data, metadata

    @staticmethod
    def _load_tiff(filepath: Path, preserve_color: bool = False) -> Tuple[np.ndarray, dict]:
        """Lädt TIFF-Dateien (inkl. 16-bit)"""
        img = Image.open(filepath)
        data = np.array(img)

        # Konvertiere zu float32
        if data.dtype == np.uint16:
            data = data.astype(np.float32) / 65535.0
        elif data.dtype == np.uint8:
            data = data.astype(np.float32) / 255.0
        else:
            data = data.astype(np.float32)

        # Falls RGB: im preserve_color-Modus als (H,W,3) behalten,
        # sonst zu Graustufen mitteln (für Astrofotografie meist s/w)
        if len(data.shape) == 3:
            if preserve_color and data.shape[2] >= 3:
                data = data[:, :, :3]
            else:
                data = np.mean(data, axis=2)

        metadata = {
            'format': 'TIFF',
            'shape': data.shape,
            'dtype': str(data.dtype),
            'mode': img.mode
        }

        return data, metadata

    @staticmethod
    def _load_standard(filepath: Path, preserve_color: bool = False) -> Tuple[np.ndarray, dict]:
        """Lädt Standard-Bildformate (PNG, JPG, BMP)"""
        img = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)

        if img is None:
            raise ValueError(f"Konnte Bild nicht laden: {filepath}")

        # Konvertiere BGR zu RGB falls nötig
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif preserve_color and len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

        # Konvertiere zu float32 und normalisiere
        if img.dtype == np.uint16:
            data = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            data = img.astype(np.float32) / 255.0
        else:
            data = img.astype(np.float32)

        # Falls RGB: im preserve_color-Modus behalten, sonst zu Graustufen mitteln
        if len(data.shape) == 3:
            if preserve_color and data.shape[2] >= 3:
                data = data[:, :, :3]
            else:
                data = np.mean(data, axis=2)

        metadata = {
            'format': filepath.suffix.upper().replace('.', ''),
            'shape': data.shape,
            'dtype': str(data.dtype)
        }

        return data, metadata

    @staticmethod
    def load_multiple(filepaths: List[str]) -> List[Tuple[np.ndarray, dict, str]]:
        """
        Lädt mehrere Bilder

        Args:
            filepaths: Liste von Dateipfaden

        Returns:
            Liste von (Bild-Array, Metadaten, Dateipfad)
        """
        images = []
        for fp in filepaths:
            try:
                data, metadata = ImageLoader.load_image(fp)
                images.append((data, metadata, str(fp)))
            except Exception as e:
                print(f"Fehler beim Laden von {fp}: {e}")
        return images

    @staticmethod
    def get_supported_files(directory: str) -> List[str]:
        """Findet alle unterstützten Bilddateien in einem Verzeichnis"""
        directory = Path(directory)
        files = []
        for ext in ImageLoader.SUPPORTED_EXTENSIONS:
            files.extend(directory.glob(f'*{ext}'))
            files.extend(directory.glob(f'*{ext.upper()}'))
        return [str(f) for f in sorted(files)]

    @staticmethod
    def save_image(data: np.ndarray, filepath: str, format: str = 'tiff',
                   header: Optional[dict] = None) -> bool:
        """
        Speichert ein Bild

        Args:
            data: Bilddaten als NumPy Array
            filepath: Zielpfad
            format: Ausgabeformat ('tiff', 'png', 'fits')
            header: Optionales Dict mit Schlüsseln, das beim FITS-Speichern
                in den PrimaryHDU-Header geschrieben wird

        Returns:
            True bei Erfolg
        """
        filepath = Path(filepath)

        # Normalisiere auf 0-1 falls nötig
        if data.max() > 1.0:
            data = data / data.max()

        # Clippen auf 0-1
        data = np.clip(data, 0, 1)

        if format.lower() == 'fits' and ASTROPY_AVAILABLE:
            # Für FITS: zu 16-bit konvertieren
            data_16bit = (data * 65535).astype(np.uint16)
            hdu = fits.PrimaryHDU(data_16bit)
            if header:
                for key, value in header.items():
                    hdu.header[key] = value
            hdu.writeto(filepath, overwrite=True)
            return True

        elif format.lower() in {'tiff', 'tif'}:
            # 16-bit TIFF
            data_16bit = (data * 65535).astype(np.uint16)
            img = Image.fromarray(data_16bit)
            img.save(filepath)
            return True

        else:
            # 8-bit für PNG/JPG
            data_8bit = (data * 255).astype(np.uint8)
            img = Image.fromarray(data_8bit)
            img.save(filepath)
            return True
