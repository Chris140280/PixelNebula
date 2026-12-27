"""
Processor Module
Hauptprozessor der alles zusammenführt:
Laden -> Kalibrierung -> Debayering -> Qualitätsprüfung -> Alignment -> Stacking -> Speichern

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any, Tuple
import time
import os
from concurrent.futures import ThreadPoolExecutor

from .image_loader import ImageLoader
from .alignment import StarAlignment
from .stacking import Stacker, StackingMethod
from .calibration import Calibrator
from .raw_loader import RawLoader, RAWPY_AVAILABLE
from .debayer import Debayer
from .quality import QualityAnalyzer, ImageQuality
from .drizzle import DrizzleStacker
from .project import Project, ProjectSettings
from .cosmetic import CosmeticCorrector
from .postprocessing import PostProcessor
from .noise import compare_noise, format_noise_report
from .master_library import MasterLibrary
from .hdr import HDRGrouper
from .comet import CometTracker, CometStacker
from .mosaic import MosaicStacker
from .gpu import GPUAccelerator, GPU_METHODS


class StackingProcessor:
    """
    Erweiterter Hauptprozessor für den kompletten Stacking-Workflow
    """

    def __init__(self):
        self.images: List[np.ndarray] = []
        self.metadata: List[dict] = []
        self.filepaths: List[str] = []
        self.aligned_images: List[np.ndarray] = []
        self.alignment_masks: List[np.ndarray] = []
        self.result: Optional[np.ndarray] = None

        # Neue Module
        self.calibrator = Calibrator()
        self.quality_analyzer = QualityAnalyzer()
        self.qualities: List[ImageQuality] = []

        # Offset-Liste für Drizzle (von Alignment)
        self.alignment_offsets: List[tuple] = []

        # Callbacks für Fortschritt
        self.progress_callback: Optional[Callable[[int, int, str], None]] = None
        self.status_callback: Optional[Callable[[str], None]] = None

        # Abbruch-Flag (thread-sicher über GIL)
        self._cancel_requested: bool = False
        self._external_cancel_check: Optional[Callable[[], bool]] = None

        # Ergebnisse zusätzlicher Analysen
        self.noise_comparison: Optional[Dict[str, float]] = None
        self.cosmetic_fixed_total: int = 0

        # Master-Bibliothek für Kalibrierungsframes
        self.master_library = MasterLibrary()

        # Multithreading
        self.max_workers: int = 0  # 0 = auto

        # GPU-Beschleunigung (lazy initialisiert)
        self.gpu: Optional[GPUAccelerator] = None

    def request_cancel(self):
        """Fordert den Abbruch der Verarbeitung an (thread-sicher)"""
        self._cancel_requested = True

    def reset_cancel(self):
        """Setzt das Abbruch-Flag zurück"""
        self._cancel_requested = False

    def _cancelled(self) -> bool:
        """Prüft ob abgebrochen werden soll (intern oder extern)"""
        if self._cancel_requested:
            return True
        if self._external_cancel_check is not None:
            return self._external_cancel_check()
        return False

    def _workers(self) -> int:
        """Ermittelt die Anzahl der Worker-Threads"""
        if self.max_workers > 0:
            return self.max_workers
        return max(1, (os.cpu_count() or 2) - 1)

    def _parallel_map(self,
                      func: Callable,
                      items: List[Any],
                      description: str) -> List[Any]:
        """
        Wendet eine Funktion parallel auf eine Liste an (Multithreading).
        Bricht bei Cancel ab und gibt Teilergebnisse zurück.
        """
        if len(items) <= 1 or self._workers() <= 1:
            results = []
            for i, item in enumerate(items):
                if self._cancelled():
                    break
                self._update_progress(i, len(items), f"{description} {i+1}/{len(items)}...")
                results.append(func(item))
            return results

        results: List[Any] = [None] * len(items)
        total = len(items)

        with ThreadPoolExecutor(max_workers=self._workers()) as executor:
            futures = {}
            for i, item in enumerate(items):
                if self._cancelled():
                    break
                futures[executor.submit(func, item)] = i

            completed = 0
            for future in futures:
                if self._cancelled():
                    break
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    self._update_status(f"Fehler bei Element {idx}: {e}")
                completed += 1
                self._update_progress(completed, total, f"{description} {completed}/{total}...")

        # None-Einträge (abgebrochen/fehlgeschlagen) entfernen
        return [r for r in results if r is not None]

    def set_progress_callback(self, callback: Callable[[int, int, str], None]):
        """Setzt Callback für Fortschrittsupdates (current, total, message)"""
        self.progress_callback = callback

    def set_status_callback(self, callback: Callable[[str], None]):
        """Setzt Callback für Statusupdates"""
        self.status_callback = callback

    def _update_progress(self, current: int, total: int, message: str):
        if self.progress_callback:
            self.progress_callback(current, total, message)

    def _update_status(self, message: str):
        if self.status_callback:
            self.status_callback(message)
        print(message)

    # ==================== LADEN ====================

    def load_images(self,
                    filepaths: List[str],
                    load_raw_bayer: bool = True) -> bool:
        """
        Lädt Bilder von Dateipfaden (inkl. RAW-Support)

        Args:
            filepaths: Liste von Dateipfaden
            load_raw_bayer: RAW als Bayer-Pattern laden (für Kalibrierung)

        Returns:
            True bei Erfolg
        """
        self._update_status(f"Lade {len(filepaths)} Bilder...")

        self.images = []
        self.metadata = []
        self.filepaths = []

        def load_one(fp: str):
            try:
                if RawLoader.is_raw_file(fp) and RAWPY_AVAILABLE:
                    if load_raw_bayer:
                        data, meta = RawLoader.load_raw_bayer(fp)
                    else:
                        data, meta = RawLoader.load_raw(fp)
                else:
                    data, meta = ImageLoader.load_image(fp)
                return (data, meta, fp)
            except Exception as e:
                self._update_status(f"Fehler bei {fp}: {e}")
                return None

        loaded = self._parallel_map(load_one, filepaths, "Lade")

        for item in loaded:
            data, meta, fp = item
            self.images.append(data)
            self.metadata.append(meta)
            self.filepaths.append(fp)

        self._update_progress(len(self.images), len(filepaths), "Laden abgeschlossen")
        self._update_status(f"{len(self.images)} Bilder erfolgreich geladen")

        return len(self.images) > 0

    # ==================== DEBAYERING ====================

    def debayer_images(self,
                       pattern: str = 'RGGB',
                       method: str = 'vng',
                       to_grayscale: bool = True) -> bool:
        """
        Debayert geladene Bayer-Bilder

        Args:
            pattern: Bayer-Pattern
            method: Debayering-Methode ('basic', 'vng', 'ea')
            to_grayscale: Zu Graustufen konvertieren (für Mono-Stacking)

        Returns:
            True bei Erfolg
        """
        if not self.images:
            return False

        # Prüfe ob überhaupt Bayer-Daten vorliegen
        is_bayer = any(m.get('data_type') in ('bayer', 'bayer_raw')
                       for m in self.metadata)

        if not is_bayer:
            self._update_status("Keine Bayer-Daten gefunden - überspringe Debayering")
            return True

        self._update_status(f"Debayere {len(self.images)} Bilder (Pattern: {pattern}, Methode: {method})...")
        start_time = time.time()

        def debayer_one(args):
            img, meta = args
            if meta.get('data_type') in ('bayer', 'bayer_raw'):
                img_pattern = Debayer.detect_pattern(meta) if not pattern else pattern

                if to_grayscale:
                    result = Debayer.debayer_to_grayscale(img, img_pattern)
                else:
                    result = Debayer.debayer(img, img_pattern, method)

                meta['data_type'] = 'grayscale' if to_grayscale else 'rgb'
                return result
            return img

        debayered = self._parallel_map(
            debayer_one,
            list(zip(self.images, self.metadata)),
            "Debayere Bild"
        )

        # Nur erfolgreich debayerte Bilder behalten (Pare mit Metadaten)
        if len(debayered) == len(self.images):
            self.images = debayered
        else:
            # Bei Abbruch: nur so viele wie verarbeitet
            self.images = debayered
            self.metadata = self.metadata[:len(debayered)]
            self.filepaths = self.filepaths[:len(debayered)]

        elapsed = time.time() - start_time
        self._update_status(f"Debayering abgeschlossen in {elapsed:.1f}s")
        self._update_progress(len(self.images), len(self.images), "Debayering fertig")

        return True

    # ==================== KALIBRIERUNG ====================

    def setup_calibration(self,
                          bias_files: List[str] = None,
                          dark_files: List[str] = None,
                          flat_files: List[str] = None) -> bool:
        """
        Richtet die Kalibrierung ein und erstellt Master-Frames

        Args:
            bias_files: Pfade zu Bias-Frames
            dark_files: Pfade zu Dark-Frames
            flat_files: Pfade zu Flat-Frames

        Returns:
            True bei Erfolg
        """
        bias_files = bias_files or []
        dark_files = dark_files or []
        flat_files = flat_files or []

        if not bias_files and not dark_files and not flat_files:
            return True  # Keine Kalibrierung gewünscht

        self._update_status("Richte Kalibrierung ein...")

        # Frames laden
        if bias_files:
            self._update_status(f"Lade {len(bias_files)} Bias-Frames...")
            self.calibrator.load_bias_frames(bias_files)

        if dark_files:
            self._update_status(f"Lade {len(dark_files)} Dark-Frames...")
            self.calibrator.load_dark_frames(dark_files)

        if flat_files:
            self._update_status(f"Lade {len(flat_files)} Flat-Frames...")
            self.calibrator.load_flat_frames(flat_files)

        # Master erstellen
        self._update_status("Erstelle Master-Kalibrierungsframes...")
        masters = self.calibrator.auto_create_masters()

        status = self.calibrator.get_status()
        self._update_status(
            f"Kalibrierung bereit: "
            f"Bias={'Ja' if status['has_master_bias'] else 'Nein'}, "
            f"Dark={'Ja' if status['has_master_dark'] else 'Nein'}, "
            f"Flat={'Ja' if status['has_master_flat'] else 'Nein'}"
        )

        return True

    def calibrate_images(self) -> bool:
        """Kalibriert alle geladenen Light-Frames"""
        if not self.images:
            return False

        status = self.calibrator.get_status()
        if not any([status['has_master_bias'], status['has_master_dark'], status['has_master_flat']]):
            self._update_status("Keine Kalibrierungs-Master vorhanden - überspringe")
            return True

        self._update_status(f"Kalibriere {len(self.images)} Bilder...")
        start_time = time.time()

        self.images = self._parallel_map(
            lambda img: self.calibrator.calibrate_image(img),
            self.images,
            "Kalibriere Bild"
        )

        elapsed = time.time() - start_time
        self._update_status(f"Kalibrierung abgeschlossen in {elapsed:.1f}s")

        return True

    # ==================== COSMETIC CORRECTION ====================

    def apply_cosmetic_correction(self,
                                  sigma: float = 5.0,
                                  max_fraction: float = 0.01) -> int:
        """
        Entfernt Hot-/Cold-Pixel aus allen geladenen Bildern.

        Returns:
            Anzahl korrigierter Pixel insgesamt
        """
        if not self.images:
            return 0

        self._update_status(f"Cosmetic Correction (sigma={sigma})...")
        start_time = time.time()

        corrector = CosmeticCorrector(sigma=sigma, max_fraction=max_fraction)
        master_dark = self.calibrator.master_dark

        self.images, self.cosmetic_fixed_total = corrector.correct_batch(
            self.images,
            master_dark=master_dark,
            progress_callback=self.progress_callback,
            cancel_check=self._cancelled,
        )

        elapsed = time.time() - start_time
        self._update_status(
            f"Cosmetic Correction abgeschlossen: {self.cosmetic_fixed_total} Pixel "
            f"korrigiert in {elapsed:.1f}s"
        )

        return self.cosmetic_fixed_total

    # ==================== QUALITÄT ====================

    def analyze_quality(self) -> List[ImageQuality]:
        """Analysiert die Qualität aller geladenen Bilder"""
        if not self.images:
            return []

        self._update_status(f"Analysiere Qualität von {len(self.images)} Bildern...")
        start_time = time.time()

        def analyze_one(args):
            img, fp = args
            try:
                return self.quality_analyzer.analyze_image(img, fp)
            except Exception as e:
                self._update_status(f"Qualitätsanalyse fehlgeschlagen für {fp}: {e}")
                return ImageQuality(filepath=fp)

        self.qualities = self._parallel_map(
            analyze_one,
            list(zip(self.images, self.filepaths)),
            "Analysiere Bild"
        )

        elapsed = time.time() - start_time
        self._update_status(f"Qualitätsanalyse abgeschlossen in {elapsed:.1f}s")

        return self.qualities

    def filter_by_quality(self,
                          min_score: float = 30.0,
                          max_fwhm: float = 0.0,
                          min_stars: int = 5) -> int:
        """
        Filtert Bilder nach Qualität

        Returns:
            Anzahl entfernter Bilder
        """
        if not self.qualities:
            self.analyze_quality()

        if not self.qualities:
            return 0

        max_fwhm = max_fwhm if max_fwhm > 0 else None

        filtered_images, indices = self.quality_analyzer.filter_by_quality(
            self.images,
            self.qualities,
            min_score=min_score,
            max_fwhm=max_fwhm,
            min_stars=min_stars,
        )

        removed = len(self.images) - len(filtered_images)

        if removed > 0:
            self._update_status(f"Qualitätsfilter: {removed} Bilder entfernt, {len(filtered_images)} verbleibend")

            self.images = filtered_images
            self.filepaths = [self.filepaths[i] for i in indices]
            self.metadata = [self.metadata[i] for i in indices]
            self.qualities = [self.qualities[i] for i in indices]

        return removed

    # ==================== ALIGNMENT ====================

    def align_images(self,
                     reference_index: int = 0,
                     method: str = 'stars',
                     **alignment_kwargs) -> bool:
        """Richtet geladene Bilder aus"""
        if not self.images:
            self._update_status("Keine Bilder geladen")
            return False

        if self._cancelled():
            return False

        self._update_status("Starte Alignment...")
        start_time = time.time()

        if method == 'rotation':
            max_angle = alignment_kwargs.pop('max_angle', 15.0)
            aligner = StarAlignment()
            self.aligned_images, self.alignment_masks = aligner.align_with_rotation(
                self.images,
                reference_index=reference_index,
                max_angle=max_angle,
                cancel_check=self._cancelled,
                progress_callback=self.progress_callback,
            )
        elif method == 'stars':
            # Robustes sternbasiertes Alignment (Translation + Rotation + Skalierung)
            aligner = StarAlignment(**alignment_kwargs)
            self.aligned_images, self.alignment_masks = aligner.align_stars(
                self.images,
                reference_index=reference_index,
                cancel_check=self._cancelled,
                progress_callback=self.progress_callback,
            )
        else:
            aligner = StarAlignment(**alignment_kwargs)
            self.aligned_images, self.alignment_masks = aligner.align_simple_translation(
                self.images,
                reference_index=reference_index,
                cancel_check=self._cancelled,
            )

        elapsed = time.time() - start_time
        self._update_status(f"Alignment abgeschlossen in {elapsed:.1f}s")

        return True

    # ==================== STACKING ====================

    def stack_images(self,
                     method: StackingMethod = 'mean',
                     normalize: bool = True,
                     use_drizzle: bool = False,
                     drizzle_scale: float = 2.0,
                     drizzle_pixfrac: float = 1.0,
                     weights: Optional[List[float]] = None,
                     use_gpu: bool = False,
                     subtract_background: bool = False,
                     background_percentile: float = 25.0,
                     white_percentile: float = 99.9,
                     **stack_kwargs) -> Optional[np.ndarray]:
        """Stackt die ausgerichteten Bilder (optional mit Drizzle oder GPU)"""
        images_to_stack = self.aligned_images if self.aligned_images else self.images

        # Gültigkeitsmasken aus dem Alignment (Warp-Ränder nicht mitstacken)
        masks = None
        if (self.aligned_images and self.alignment_masks
                and len(self.alignment_masks) == len(images_to_stack)):
            masks = self.alignment_masks

        if not images_to_stack:
            self._update_status("Keine Bilder zum Stacken")
            return None

        if self._cancelled():
            return None

        start_time = time.time()

        # GPU-Pfad (nur median/sigma_clip, ohne Drizzle/Gewichte/Masken)
        if (use_gpu and not use_drizzle and weights is None and masks is None
                and method in GPU_METHODS):
            if self.gpu is None:
                self.gpu = GPUAccelerator()

            gpu_result = self.gpu.stack(
                method,
                images_to_stack,
                sigma=stack_kwargs.get('sigma', 2.0),
                max_iterations=stack_kwargs.get('max_iterations', 5),
            )

            if gpu_result is not None:
                self._update_status(f"GPU-Stacking ({self.gpu.device_name}) abgeschlossen")
                self.result = gpu_result
                self._finalize_result(normalize, subtract_background, background_percentile, white_percentile)
                elapsed = time.time() - start_time
                self._update_status(f"Stacking abgeschlossen in {elapsed:.1f}s")
                return self.result
            # Bei None: Fallback auf CPU (weiter unten)

        if use_drizzle:
            self._update_status(
                f"Drizzle-Stacking: {len(images_to_stack)} Bilder, "
                f"Scale={drizzle_scale}x, Pixfrac={drizzle_pixfrac}..."
            )

            drizzler = DrizzleStacker(scale=drizzle_scale, pixfrac=drizzle_pixfrac)
            self.result = drizzler.stack(
                images_to_stack,
                offsets=self.alignment_offsets if self.alignment_offsets else None,
                progress_callback=self.progress_callback,
            )
        else:
            self._update_status(f"Stacke {len(images_to_stack)} Bilder mit Methode '{method}'...")

            if weights is not None and method in ('mean', 'sum'):
                # Qualitäts-gewichtetes Stacking
                self.result = Stacker.stack_weighted(images_to_stack, weights, masks=masks)
            else:
                self.result = Stacker.stack(method, images_to_stack, masks=masks, **stack_kwargs)

        self._finalize_result(normalize, subtract_background, background_percentile, white_percentile)

        elapsed = time.time() - start_time
        self._update_status(f"Stacking abgeschlossen in {elapsed:.1f}s")

        return self.result

    def _finalize_result(self,
                         normalize: bool,
                         subtract_background: bool,
                         background_percentile: float,
                         white_percentile: float = 99.9) -> None:
        """Finale Bildtransformation nach dem Stacking.

        normalize=True: Astro-Stretch (Schwarzpunkt auf Himmelssniveau,
        Arcsinh-Kurve) -> schwarzer Himmel statt Grauschleier.
        normalize=False + subtract_background=True: nur Pedestal abziehen.
        """
        if self.result is None:
            return

        if normalize:
            # Schwarzpunkt = Himmelssniveau wenn Hintergrundabzug aktiv,
            # sonst klassisch der 0.5-Percentile
            black_pct = background_percentile if subtract_background else 0.5
            self.result = Stacker.stretch_astro(
                self.result,
                black_percentile=black_pct,
                white_percentile=white_percentile,
            )
            self._update_status(
                f"Astro-Stretch angewendet (Schwarzpunkt-Percentile {black_pct:g}, "
                f"Weißpunkt-Percentile {white_percentile:g})")
        elif subtract_background:
            self.result = Stacker.subtract_background_pedestal(
                self.result, percentile=background_percentile)
            self._update_status(
                f"Himmelshintergrund abgezogen (Percentile {background_percentile:g})")

    # ==================== HDR / COMET / MOSAIC ====================

    def stack_hdr(self,
                  method: StackingMethod = 'mean',
                  saturation: float = 0.95,
                  **stack_kwargs) -> Optional[np.ndarray]:
        """
        Stackt Belichtungsreihen: gruppiert nach Belichtungszeit,
        stackt jede Gruppe und kombiniert zu einem HDR-Bild.
        """
        images_to_stack = self.aligned_images if self.aligned_images else self.images

        if not images_to_stack:
            self._update_status("Keine Bilder zum Stacken")
            return None

        # Gruppierung braucht Metadaten/Pfade der tatsächlich gestackten Bilder
        metadatas = self.metadata
        filepaths = self.filepaths
        if self.aligned_images and len(self.aligned_images) != len(self.images):
            metadatas = self.metadata[:len(self.aligned_images)]
            filepaths = self.filepaths[:len(self.aligned_images)]

        self._update_status("HDR: Gruppiere Frames nach Belichtungszeit...")
        groups = HDRGrouper.group_frames(metadatas, filepaths)

        if len(groups) <= 1:
            self._update_status("HDR: Nur eine Belichtungsgruppe gefunden - normales Stacking")
            return self.stack_images(method=method, **stack_kwargs)

        self._update_status(
            f"HDR: {len(groups)} Belichtungsgruppen: "
            + ", ".join(f"{e}s ({len(idx)} Frames)" for e, idx in sorted(groups.items()))
        )

        group_stacks: Dict[float, np.ndarray] = {}
        for exposure, indices in sorted(groups.items()):
            if self._cancelled():
                return None
            group_images = [images_to_stack[i] for i in indices if i < len(images_to_stack)]
            if not group_images:
                continue
            self._update_status(f"HDR: Stacke Gruppe {exposure}s ({len(group_images)} Frames)...")
            stack_kwargs_copy = dict(stack_kwargs)
            group_stacks[exposure] = Stacker.stack(method, group_images, **stack_kwargs_copy)

        if not group_stacks:
            return None

        self._update_status("HDR: Kombiniere Belichtungsgruppen...")
        self.result = HDRGrouper.merge_stacks(group_stacks, saturation=saturation)

        return self.result

    def stack_comet(self,
                    comet_pos: Tuple[float, float],
                    method: StackingMethod = 'mean',
                    radius: int = 100,
                    template_size: int = 64,
                    search_radius: int = 300,
                    use_gpu: bool = False,
                    **stack_kwargs) -> Optional[np.ndarray]:
        """
        Comet-Stacking: trackt den Kometen, stackt auf ihn aligned
        und kombiniert mit dem Stern-Stack.
        """
        images_to_stack = self.aligned_images if self.aligned_images else self.images

        if not images_to_stack:
            self._update_status("Keine Bilder zum Stacken")
            return None

        # 1. Stern-Stack (normal)
        self._update_status("Comet: Erstelle Stern-Stack...")
        star_stack = self.stack_images(method=method, normalize=False, use_gpu=use_gpu, **stack_kwargs)
        if star_stack is None:
            return None

        if self._cancelled():
            return None

        # 2. Komet tracken (auf den stern-alignierten Bildern,
        #    damit die Positionen im gleichen Koordinatensystem liegen)
        track_images = self.aligned_images if self.aligned_images else self.images

        self._update_status("Comet: Tracking des Kometen...")
        tracker = CometTracker(template_size=template_size, search_radius=search_radius)
        positions = tracker.track(
            track_images,
            reference_index=0,
            comet_pos=comet_pos,
            progress_callback=self.progress_callback,
            cancel_check=self._cancelled,
        )

        if self._cancelled():
            return None

        # 3. Auf Kometen ausrichten und stacken
        self._update_status("Comet: Aligniere auf Kometen und stacke...")
        comet_aligned = CometStacker.align_on_comet(
            track_images,
            positions,
            reference_index=0,
            progress_callback=self.progress_callback,
        )
        comet_stack = Stacker.stack(method, comet_aligned, **stack_kwargs)

        # 4. Kombinieren
        self._update_status("Comet: Kombiniere Stern- und Komet-Stack...")
        self.result = CometStacker.combine(
            star_stack, comet_stack,
            comet_pos=comet_pos,
            radius=radius,
        )

        return self.result

    def stack_mosaic(self,
                     method: StackingMethod = 'mean',
                     panel_threshold: float = 0.6,
                     **stack_kwargs) -> Optional[np.ndarray]:
        """
        Mosaik-Stacking: gruppiert Frames in Panels, stackt jedes Panel
        und setzt die Panels zu einem Gesamtbild zusammen.
        """
        images_to_stack = self.aligned_images if self.aligned_images else self.images

        if not images_to_stack:
            self._update_status("Keine Bilder zum Stacken")
            return None

        h, w = images_to_stack[0].shape[:2]
        threshold = panel_threshold * w

        self._update_status("Mosaik: Berechne Frame-Offsets...")
        offsets = MosaicStacker.compute_offsets(images_to_stack)

        panels = MosaicStacker.group_into_panels(offsets, threshold)
        self._update_status(f"Mosaik: {len(panels)} Panels gefunden")

        if len(panels) <= 1:
            self._update_status("Mosaik: Nur ein Panel gefunden - normales Stacking")
            return self.stack_images(method=method, **stack_kwargs)

        # Jedes Panel stacken
        panel_stacks = []
        for p, indices in enumerate(panels):
            if self._cancelled():
                return None
            panel_images = [images_to_stack[i] for i in indices]
            self._update_status(f"Mosaik: Stacke Panel {p+1}/{len(panels)} ({len(panel_images)} Frames)...")
            panel_stacks.append(Stacker.stack(method, panel_images, **stack_kwargs))

        # Panels zusammensetzen
        self._update_status("Mosaik: Setze Panels zusammen...")
        self.result = MosaicStacker.stitch_panels(
            panel_stacks,
            progress_callback=self.progress_callback,
        )

        return self.result

    # ==================== NACHTBEARBEITUNG ====================

    def postprocess_result(self, settings: ProjectSettings) -> Optional[np.ndarray]:
        """Wendet die Nachbearbeitung auf das Ergebnis an"""
        if self.result is None:
            return None

        self._update_status("Nachbearbeitung...")
        self.result = PostProcessor.process(
            self.result,
            background_extraction=settings.post_background_extraction,
            background_scale=settings.post_background_scale,
            background_method=settings.post_background_method,
            color_calibration=settings.post_color_calibration,
            stretch_method=settings.post_stretch_method,
            stretch_factor=settings.post_stretch_factor,
            black_point=settings.post_black_point,
            gamma=settings.post_gamma,
            target_background=settings.post_target_background,
        )
        return self.result

    def compute_noise_report(self) -> Optional[str]:
        """Berechnet den Rauschvergleich zwischen Einzelbild und Stack"""
        images_to_stack = self.aligned_images if self.aligned_images else self.images

        if self.result is None or not images_to_stack:
            return None

        self.noise_comparison = compare_noise(
            images_to_stack[0],
            self.result,
            num_frames=len(images_to_stack),
        )
        return format_noise_report(self.noise_comparison)

    # ==================== SPEICHERN ====================

    def save_result(self,
                    filepath: str,
                    format: str = 'tiff',
                    apply_stretch: bool = True,
                    **stretch_kwargs) -> bool:
        """Speichert das Ergebnis"""
        if self.result is None:
            self._update_status("Kein Ergebnis zum Speichern")
            return False

        result = self.result.copy()

        # RGB oder Graustufen?
        if len(result.shape) == 3:
            # RGB Bild speichern
            if apply_stretch:
                for c in range(result.shape[2]):
                    result[:, :, c] = Stacker.apply_stretch(result[:, :, c], **stretch_kwargs)
            success = self._save_rgb(result, filepath, format)
        else:
            if apply_stretch:
                result = Stacker.apply_stretch(result, **stretch_kwargs)
            success = ImageLoader.save_image(result, filepath, format)

        if success:
            self._update_status(f"Ergebnis gespeichert: {filepath}")
        else:
            self._update_status(f"Fehler beim Speichern: {filepath}")

        return success

    def _save_rgb(self, data: np.ndarray, filepath: str, format: str) -> bool:
        """Speichert RGB-Bild (OpenCV, da PIL kein 16-bit RGB kann)"""
        data = np.clip(data, 0, 1)
        bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)

        if format.lower() in ('tiff', 'tif'):
            data_16 = (bgr * 65535).astype(np.uint16)
            return cv2.imwrite(filepath, data_16)
        else:
            data_8 = (bgr * 255).astype(np.uint8)
            return cv2.imwrite(filepath, data_8)

    # ==================== KOMPLETTER WORKFLOW ====================

    def process_project(self,
                        project: Project,
                        output_path: str,
                        cancel_check: Optional[Callable[[], bool]] = None) -> bool:
        """
        Verarbeitet ein komplettes Projekt mit allen Einstellungen

        Args:
            project: Das Projekt mit allen Einstellungen
            output_path: Ausgabepfad
            cancel_check: Funktion die True zurückgibt wenn abgebrochen werden soll

        Returns:
            True bei Erfolg
        """
        s = project.settings

        # Hinweis: Das Cancel-Flag wird nicht zurückgesetzt, damit ein
        # Abbruch der kurz nach dem Start angefordert wird, nicht verloren
        # geht. Aufrufer verwenden einen frischen Processor pro Lauf
        # oder rufen reset_cancel() auf.
        self._external_cancel_check = cancel_check
        self.max_workers = s.max_workers

        def check_cancel() -> bool:
            return self._cancelled()

        # 1. Laden (manuell ausgeschlossene Frames ueberspringen)
        excluded = set(project.excluded_light_files)
        light_files = [f for f in project.light_files if f not in excluded]
        if excluded:
            self._update_status(f"{len(excluded)} Frame(s) manuell ausgeschlossen "
                         f"(Blink-Comparator) — {len(light_files)} verbleiben")
        if not light_files:
            self._update_status("Keine Frames uebrig (alle ausgeschlossen?)")
            return False
        if not self.load_images(light_files, load_raw_bayer=s.raw_enabled):
            return False
        if check_cancel():
            return False

        # 2. Debayering (bei RAW)
        if s.raw_enabled:
            if not self.debayer_images(
                pattern=s.bayer_pattern,
                method=s.debayer_method,
                to_grayscale=s.debayer_to_grayscale,
            ):
                return False
        if check_cancel():
            return False

        # 3. Kalibrierung
        if s.calibration_enabled:
            self.setup_calibration(
                bias_files=s.bias_files,
                dark_files=s.dark_files,
                flat_files=s.flat_files,
            )

            # Fertige Master aus der Bibliothek laden (überschreiben erstellte)
            for frame_type, path in (('bias', s.master_bias_file),
                                     ('dark', s.master_dark_file),
                                     ('flat', s.master_flat_file)):
                if path and Path(path).exists():
                    if self.calibrator.load_master(frame_type, path):
                        self._update_status(f"Master-{frame_type} aus Bibliothek geladen: {Path(path).name}")

            if not self.calibrate_images():
                return False
        if check_cancel():
            return False

        # 3b. Cosmetic Correction (Hot-/Cold-Pixel)
        if s.cosmetic_enabled:
            self.apply_cosmetic_correction(
                sigma=s.cosmetic_sigma,
                max_fraction=s.cosmetic_max_fraction,
            )
        if check_cancel():
            return False

        # 4. Qualitätsanalyse und Filter
        weights = None
        if s.quality_filter_enabled or s.weight_by_quality:
            self.analyze_quality()
            if s.quality_filter_enabled:
                self.filter_by_quality(
                    min_score=s.quality_min_score,
                    max_fwhm=s.quality_max_fwhm,
                    min_stars=s.quality_min_stars,
                )
            if s.weight_by_quality and self.qualities:
                # Gewichte aus Qualitäts-Scores (min. 10% damit nichts ganz verschwindet)
                scores = np.array([q.score for q in self.qualities], dtype=np.float32)
                weights = (0.1 + 0.9 * scores / 100.0).tolist()
        if check_cancel():
            return False

        # 5. Alignment
        if s.align_enabled:
            if s.align_method == 'rotation':
                align_kwargs = {'max_angle': s.align_max_angle}
            else:
                align_kwargs = {
                    'num_stars': s.align_num_stars,
                    'threshold': s.align_threshold,
                }
            if not self.align_images(
                method=s.align_method,
                **align_kwargs,
            ):
                return False
        if check_cancel():
            return False

        # 6. Stacking (ggf. HDR / Comet / Mosaik)
        stack_kwargs = {}
        if s.stack_method in ('sigma_clip', 'winsorized_sigma_clip'):
            stack_kwargs['sigma'] = s.stack_sigma

        if s.mosaic_enabled:
            result = self.stack_mosaic(
                method=s.stack_method,
                panel_threshold=s.mosaic_panel_threshold,
                **stack_kwargs,
            )
        elif s.comet_enabled:
            result = self.stack_comet(
                comet_pos=(s.comet_x, s.comet_y),
                method=s.stack_method,
                radius=s.comet_radius,
                template_size=s.comet_template_size,
                search_radius=s.comet_search_radius,
                use_gpu=s.gpu_enabled,
                **stack_kwargs,
            )
        elif s.hdr_enabled:
            result = self.stack_hdr(
                method=s.stack_method,
                saturation=s.hdr_saturation,
                **stack_kwargs,
            )
        else:
            result = self.stack_images(
                method=s.stack_method,
                normalize=s.stack_normalize,
                use_drizzle=s.drizzle_enabled,
                drizzle_scale=s.drizzle_scale,
                drizzle_pixfrac=s.drizzle_pixfrac,
                weights=weights,
                use_gpu=s.gpu_enabled,
                subtract_background=s.stack_background_subtract,
                background_percentile=s.stack_background_percentile,
                white_percentile=s.stack_white_percentile,
                **stack_kwargs,
            )

        if result is None:
            return False
        if check_cancel():
            return False

        # 6b. Rauschbericht
        if s.noise_report:
            report = self.compute_noise_report()
            if report:
                self._update_status(report)

        # 6c. Nachbearbeitung
        if s.post_enabled:
            self.postprocess_result(s)
        if check_cancel():
            return False

        # 7. Speichern (Stretching nur wenn keine Nachbearbeitung lief)
        apply_stretch = s.output_stretch and not s.post_enabled
        stretch_kwargs = {'gamma': s.output_gamma} if apply_stretch else {}
        return self.save_result(
            output_path,
            format=s.output_format,
            apply_stretch=apply_stretch,
            **stretch_kwargs,
        )

    def process_full(self,
                     filepaths: List[str],
                     output_path: str,
                     align: bool = True,
                     align_method: str = 'stars',
                     stack_method: StackingMethod = 'mean',
                     output_format: str = 'tiff',
                     **kwargs) -> bool:
        """
        Vereinfachter Workflow (Abwärtskompatibilität)
        """
        # Erstelle temporäres Projekt
        project = Project(
            name="Schnell-Stacking",
            light_files=filepaths,
        )
        project.settings.align_enabled = align
        project.settings.align_method = align_method
        project.settings.stack_method = stack_method
        project.settings.output_format = output_format

        # Override mit kwargs
        if 'align_kwargs' in kwargs:
            ak = kwargs['align_kwargs']
            project.settings.align_num_stars = ak.get('num_stars', 50)
            project.settings.align_threshold = ak.get('threshold', 0.1)

        if 'stack_kwargs' in kwargs:
            sk = kwargs['stack_kwargs']
            project.settings.stack_sigma = sk.get('sigma', 2.0)

        if 'stretch_kwargs' in kwargs:
            stk = kwargs['stretch_kwargs']
            project.settings.output_gamma = stk.get('gamma', 1.0)

        return self.process_project(project, output_path)

    # ==================== HILFSFUNKTIONEN ====================

    def get_image_count(self) -> int:
        """Gibt Anzahl geladener Bilder zurück"""
        return len(self.images)

    def get_image_preview(self, index: int = 0, max_size: int = 512) -> Optional[np.ndarray]:
        """Erstellt eine Vorschau eines Bildes"""
        images = self.aligned_images if self.aligned_images else self.images

        if not images or index >= len(images):
            return None

        img = images[index].copy()

        # RGB zu Graustufen für Vorschau
        if len(img.shape) == 3:
            img = np.mean(img, axis=2)

        img = Stacker.normalize_result(img, method='percentile')

        h, w = img.shape[:2]
        scale = min(max_size / h, max_size / w)
        if scale < 1.0:
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))

        img = (img * 255).astype(np.uint8)
        return img

    def get_quality_report(self) -> str:
        """Gibt Qualitätsbericht als String zurück"""
        if not self.qualities:
            return "Keine Qualitätsdaten vorhanden"

        lines = ["=" * 70, "QUALITÄTSBERICHT", "=" * 70]
        lines.append(f"{'Datei':<35} {'Sterne':>7} {'FWHM':>7} {'Score':>7}")
        lines.append("-" * 70)

        for q in self.qualities:
            name = Path(q.filepath).name[:33] if q.filepath else "Unbekannt"
            lines.append(
                f"{name:<35} {q.star_count:>7} {q.median_fwhm:>7.2f} {q.score:>7.1f}"
            )

        lines.append("-" * 70)
        avg_score = np.mean([q.score for q in self.qualities])
        lines.append(f"Durchschnitts-Score: {avg_score:.1f}")
        lines.append("=" * 70)

        return "\n".join(lines)

    def clear(self):
        """Löscht alle geladenen Daten"""
        self.images = []
        self.metadata = []
        self.filepaths = []
        self.aligned_images = []
        self.alignment_masks = []
        self.result = None
        self.qualities = []
        self.alignment_offsets = []
        self.noise_comparison = None
        self.cosmetic_fixed_total = 0
        self._cancel_requested = False
        self.calibrator.clear()
