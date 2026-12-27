"""
Master Library Module
Bibliothek für Master-Kalibrierungsframes (Bias/Dark/Flat) zum Wiederverwenden

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

from .image_loader import ImageLoader, ASTROPY_AVAILABLE

try:
    from astropy.io import fits
except ImportError:
    fits = None


DEFAULT_LIBRARY_DIR = Path.home() / ".pixelnebula" / "masters"

FRAME_TYPES = ('bias', 'dark', 'flat')


class MasterLibrary:
    """
    Verwaltet eine Bibliothek von Master-Kalibrierungsframes.

    Master-Frames werden als FITS (float32, verlustfrei) mit einer
    JSON-Sidecar-Datei für Metadaten gespeichert, so dass sie in
    späteren Sessions wiederverwendet werden können.
    """

    def __init__(self, library_dir: Optional[str] = None):
        self.library_dir = Path(library_dir) if library_dir else DEFAULT_LIBRARY_DIR

    def _ensure_dirs(self):
        for frame_type in FRAME_TYPES:
            (self.library_dir / frame_type).mkdir(parents=True, exist_ok=True)

    def save_master(self,
                    frame_type: str,
                    data: np.ndarray,
                    metadata: Optional[Dict[str, Any]] = None,
                    name: Optional[str] = None) -> Optional[str]:
        """
        Speichert einen Master-Frame in der Bibliothek.

        Args:
            frame_type: 'bias', 'dark' oder 'flat'
            data: Bilddaten (float)
            metadata: Zusätzliche Metadaten (Kamera, Temperatur, Belichtung...)
            name: Optionaler Name (default: Zeitstempel)

        Returns:
            Pfad zur gespeicherten Datei oder None bei Fehler
        """
        if frame_type not in FRAME_TYPES:
            raise ValueError(f"Ungültiger Frame-Typ: {frame_type}")

        self._ensure_dirs()

        if name is None:
            name = datetime.now().strftime("%Y%m%d_%H%M%S")

        base = self.library_dir / frame_type / name
        data = np.asarray(data, dtype=np.float32)

        # Als FITS float32 speichern (verlustfrei), Fallback TIFF
        if ASTROPY_AVAILABLE and fits is not None:
            filepath = base.with_suffix('.fits')
            try:
                hdu = fits.PrimaryHDU(data)
                hdu.writeto(filepath, overwrite=True)
            except Exception as e:
                print(f"Fehler beim Speichern des Masters: {e}")
                return None
        else:
            filepath = base.with_suffix('.tiff')
            if not ImageLoader.save_image(data, str(filepath), format='tiff'):
                return None

        # Metadaten-Sidecar
        meta = {
            'frame_type': frame_type,
            'name': name,
            'created': datetime.now().isoformat(),
            'shape': list(data.shape),
            'dtype': str(data.dtype),
            'file': filepath.name,
            'min': float(data.min()),
            'max': float(data.max()),
            'mean': float(data.mean()),
        }
        if metadata:
            meta.update(metadata)

        meta_path = base.with_suffix('.json')
        try:
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Fehler beim Speichern der Metadaten: {e}")

        return str(filepath)

    def list_masters(self, frame_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Listet alle Master-Frames der Bibliothek.

        Args:
            frame_type: Optional auf Typ filtern ('bias', 'dark', 'flat')

        Returns:
            Liste von Metadaten-Dictionaries (mit 'path' zum Bild)
        """
        entries = []

        types = [frame_type] if frame_type else FRAME_TYPES
        for ft in types:
            type_dir = self.library_dir / ft
            if not type_dir.exists():
                continue

            for meta_path in sorted(type_dir.glob('*.json')):
                try:
                    with open(meta_path, 'r', encoding='utf-8') as f:
                        meta = json.load(f)

                    image_path = meta_path.with_suffix('').with_suffix(
                        '.fits' if (type_dir / (meta_path.stem + '.fits')).exists() else '.tiff'
                    )
                    # Robuster: Datei aus Meta oder raten
                    candidate = type_dir / meta.get('file', '')
                    if candidate.exists():
                        image_path = candidate

                    meta['path'] = str(image_path)
                    meta['meta_path'] = str(meta_path)
                    entries.append(meta)
                except Exception as e:
                    print(f"Fehler beim Lesen von {meta_path}: {e}")

        return entries

    def load_master(self, path_or_entry) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Lädt einen Master-Frame aus der Bibliothek.

        Args:
            path_or_entry: Pfad zur Bilddatei oder Eintrag aus list_masters()

        Returns:
            Tuple (Bilddaten, Metadaten); Daten None bei Fehler
        """
        if isinstance(path_or_entry, dict):
            image_path = path_or_entry.get('path', '')
            meta = dict(path_or_entry)
        else:
            image_path = str(path_or_entry)
            meta = {}

        image_path = Path(image_path)
        if not image_path.exists():
            return None, meta

        # Sidecar-Metadaten laden falls vorhanden
        meta_path = image_path.with_suffix('.json')
        if meta_path.exists() and not meta:
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
            except Exception:
                pass

        try:
            data, _ = ImageLoader.load_image(str(image_path))
            return data.astype(np.float32), meta
        except Exception as e:
            print(f"Fehler beim Laden des Masters: {e}")
            return None, meta

    def delete_master(self, path_or_entry) -> bool:
        """Löscht einen Master-Frame inkl. Metadaten"""
        if isinstance(path_or_entry, dict):
            image_path = Path(path_or_entry.get('path', ''))
            meta_path = Path(path_or_entry.get('meta_path', ''))
        else:
            image_path = Path(str(path_or_entry))
            meta_path = image_path.with_suffix('.json')

        try:
            if image_path.exists():
                image_path.unlink()
            if meta_path and meta_path.exists():
                meta_path.unlink()
            return True
        except Exception as e:
            print(f"Fehler beim Löschen: {e}")
            return False

    def find_compatible(self,
                        frame_type: str,
                        shape: Tuple[int, int],
                        max_age_days: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Findet Master-Frames die zur gegebenen Bildgröße passen.

        Args:
            frame_type: 'bias', 'dark' oder 'flat'
            shape: Benötigte Bildgröße (H, W)
            max_age_days: Optional maximales Alter in Tagen

        Returns:
            Liste passender Einträge (neueste zuerst)
        """
        candidates = []
        for entry in self.list_masters(frame_type):
            entry_shape = tuple(entry.get('shape', []))
            if len(entry_shape) >= 2 and entry_shape[:2] != tuple(shape[:2]):
                continue

            if max_age_days is not None and entry.get('created'):
                try:
                    created = datetime.fromisoformat(entry['created'])
                    age = (datetime.now() - created).days
                    if age > max_age_days:
                        continue
                except ValueError:
                    pass

            candidates.append(entry)

        # Neueste zuerst
        candidates.sort(key=lambda e: e.get('created', ''), reverse=True)
        return candidates
