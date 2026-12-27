"""
Project Module
Speichern und Laden von PixelNebula-Projekten

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime


PROJECT_EXTENSION = '.pnb'
PROJECT_VERSION = 1


@dataclass
class ProjectSettings:
    """Einstellungen für ein Stacking-Projekt"""
    # Alignment
    align_enabled: bool = True
    align_method: str = 'stars'
    align_num_stars: int = 50
    align_threshold: float = 0.1
    align_max_angle: float = 15.0  # Max. Suchwinkel fuer Rotations-Alignment (Grad)

    # Stacking
    stack_method: str = 'mean'
    stack_sigma: float = 2.0
    stack_normalize: bool = True
    stack_background_subtract: bool = True  # Himmelshintergrund vor Normalisierung abziehen
    stack_background_percentile: float = 25.0  # Percentile das als Himmelssniveau gilt
    stack_white_percentile: float = 99.9  # Weißpunkt-Percentile fuer den Astro-Stretch

    # Kalibrierung
    calibration_enabled: bool = False
    bias_files: List[str] = field(default_factory=list)
    dark_files: List[str] = field(default_factory=list)
    flat_files: List[str] = field(default_factory=list)

    # Fertige Master-Frames aus der Bibliothek (überschreiben erstellte Master)
    master_bias_file: str = ""
    master_dark_file: str = ""
    master_flat_file: str = ""

    # RAW/Debayering
    raw_enabled: bool = False
    bayer_pattern: str = 'RGGB'
    debayer_method: str = 'vng'
    debayer_to_grayscale: bool = False

    # Qualität
    quality_filter_enabled: bool = False
    quality_min_score: float = 30.0
    quality_max_fwhm: float = 0.0  # 0 = kein Limit
    quality_min_stars: int = 5

    # Drizzle
    drizzle_enabled: bool = False
    drizzle_scale: float = 2.0
    drizzle_pixfrac: float = 1.0

    # Ausgabe
    output_format: str = 'tiff'
    output_stretch: bool = True
    output_gamma: float = 1.0

    # Erweiterte Stacking-Optionen
    weight_by_quality: bool = False  # Frames nach Qualitäts-Score gewichten

    # Cosmetic Correction (Hot-/Cold-Pixel)
    cosmetic_enabled: bool = False
    cosmetic_sigma: float = 5.0
    cosmetic_max_fraction: float = 0.01

    # Nachbearbeitung (Post-Processing)
    post_enabled: bool = False
    post_background_extraction: bool = False
    post_background_scale: int = 50
    post_background_method: str = 'median'  # 'median' oder 'gaussian'
    post_color_calibration: bool = False
    post_stretch_method: str = 'arcsinh'  # 'none', 'linear', 'gamma', 'arcsinh', 'histogram'
    post_stretch_factor: float = 10.0
    post_black_point: float = -1.0  # -1 = automatisch (Median)
    post_gamma: float = 2.2
    post_target_background: float = 0.0  # 0 = Hintergrund nicht künstlich anheben

    # HDR / Belichtungsreihen
    hdr_enabled: bool = False
    hdr_saturation: float = 0.95

    # Comet-Stacking
    comet_enabled: bool = False
    comet_x: float = 0.0  # Position im Referenzbild
    comet_y: float = 0.0
    comet_radius: int = 100
    comet_template_size: int = 64
    comet_search_radius: int = 300

    # Mosaik/Panels
    mosaic_enabled: bool = False
    mosaic_panel_threshold: float = 0.6  # Anteil der Bildbreite

    # Performance
    max_workers: int = 0  # 0 = auto (CPU-Kernzahl)
    gpu_enabled: bool = True  # OpenCL-Beschleunigung (Median/Sigma-Clip), mit CPU-Fallback

    # Rauschbericht nach dem Stacking
    noise_report: bool = True


@dataclass
class Project:
    """Ein PixelNebula Projekt"""
    name: str = "Unbenannt"
    version: int = PROJECT_VERSION
    created: str = ""
    modified: str = ""
    author: str = "CHFDev - Christian Franke"

    # Dateilisten
    light_files: List[str] = field(default_factory=list)
    # Light Frames, die im Blink-Comparator manuell ausgeschlossen wurden
    excluded_light_files: List[str] = field(default_factory=list)

    # Einstellungen
    settings: ProjectSettings = field(default_factory=ProjectSettings)

    # Pfad zum Projekt (wird beim Speichern gesetzt)
    project_path: str = ""

    def __post_init__(self):
        if not self.created:
            self.created = datetime.now().isoformat()
        if not self.modified:
            self.modified = self.created

    def touch(self):
        """Aktualisiert den Modified-Zeitstempel"""
        self.modified = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Konvertiert zu Dictionary für JSON"""
        return {
            'name': self.name,
            'version': self.version,
            'created': self.created,
            'modified': self.modified,
            'author': self.author,
            'light_files': self.light_files,
            'excluded_light_files': self.excluded_light_files,
            'settings': asdict(self.settings),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Project':
        """Erstellt Projekt aus Dictionary"""
        settings_data = data.get('settings', {})
        settings = ProjectSettings(**{
            k: v for k, v in settings_data.items()
            if k in ProjectSettings.__dataclass_fields__
        })

        return cls(
            name=data.get('name', 'Unbenannt'),
            version=data.get('version', PROJECT_VERSION),
            created=data.get('created', ''),
            modified=data.get('modified', ''),
            author=data.get('author', 'CHFDev - Christian Franke'),
            light_files=data.get('light_files', []),
            excluded_light_files=data.get('excluded_light_files', []),
            settings=settings,
        )


class ProjectManager:
    """Verwaltet PixelNebula Projekte"""

    @staticmethod
    def save_project(project: Project, filepath: str) -> bool:
        """
        Speichert ein Projekt als .pnb Datei

        Args:
            project: Das Projekt
            filepath: Zielpfad (Endung .pnb wird automatisch ergänzt)

        Returns:
            True bei Erfolg
        """
        filepath = Path(filepath)
        if filepath.suffix.lower() != PROJECT_EXTENSION:
            filepath = filepath.with_suffix(PROJECT_EXTENSION)

        project.touch()
        project.project_path = str(filepath.absolute())

        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(project.to_dict(), f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Fehler beim Speichern: {e}")
            return False

    @staticmethod
    def load_project(filepath: str) -> Optional[Project]:
        """
        Lädt ein Projekt aus einer .pnb Datei

        Args:
            filepath: Pfad zur Projektdatei

        Returns:
            Project oder None bei Fehler
        """
        filepath = Path(filepath)

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            project = Project.from_dict(data)
            project.project_path = str(filepath.absolute())

            # Relative Pfade auflösen (relativ zum Projektordner)
            base_dir = filepath.parent
            project.light_files = [
                str(base_dir / f) if not os.path.isabs(f) else f
                for f in project.light_files
            ]
            project.excluded_light_files = [
                str(base_dir / f) if not os.path.isabs(f) else f
                for f in project.excluded_light_files
            ]
            project.settings.bias_files = [
                str(base_dir / f) if not os.path.isabs(f) else f
                for f in project.settings.bias_files
            ]
            project.settings.dark_files = [
                str(base_dir / f) if not os.path.isabs(f) else f
                for f in project.settings.dark_files
            ]
            project.settings.flat_files = [
                str(base_dir / f) if not os.path.isabs(f) else f
                for f in project.settings.flat_files
            ]

            return project
        except Exception as e:
            print(f"Fehler beim Laden: {e}")
            return None

    @staticmethod
    def make_paths_relative(project: Project, base_dir: Optional[str] = None) -> Project:
        """
        Konvertiert absolute Pfade zu relativen (für Portabilität)

        Args:
            project: Das Projekt
            base_dir: Basisverzeichnis (default: Projektordner)

        Returns:
            Projekt mit relativen Pfaden
        """
        if base_dir is None and project.project_path:
            base_dir = str(Path(project.project_path).parent)

        if not base_dir:
            return project

        base = Path(base_dir)

        def make_rel(path: str) -> str:
            p = Path(path)
            if p.is_absolute():
                try:
                    return str(p.relative_to(base))
                except ValueError:
                    return path  # Nicht relativierbar (anderes Laufwerk)
            return path

        project.light_files = [make_rel(f) for f in project.light_files]
        project.excluded_light_files = [make_rel(f) for f in project.excluded_light_files]
        project.settings.bias_files = [make_rel(f) for f in project.settings.bias_files]
        project.settings.dark_files = [make_rel(f) for f in project.settings.dark_files]
        project.settings.flat_files = [make_rel(f) for f in project.settings.flat_files]

        return project

    @staticmethod
    def get_file_filter() -> List[Tuple[str, str]]:
        """Gibt Dateifilter für Dialoge zurück"""
        return [
            ("PixelNebula Projekt", f"*{PROJECT_EXTENSION}"),
            ("Alle Dateien", "*.*"),
        ]
