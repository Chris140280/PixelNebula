"""
PostProcessing Window GUI
Visuelle, astrofotografie-spezifische Bildnachbearbeitung mit Live-Vorschau

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Callable

from PIL import Image, ImageTk

from core.image_loader import ImageLoader
from core.raw_loader import RawLoader, RAWPY_AVAILABLE
from core.postprocessing import (
    VisualAdjustments, apply_visual, PostProcessor,
)


PREVIEW_MAX_SIZE = 720
HISTOGRAM_WIDTH = 512
HISTOGRAM_HEIGHT = 110


class PostProcessingWindow:
    """
    Eigenstaendiges Fenster fuer visuelle Astro-Bildnachbearbeitung.

    - Live-Vorschau (verkleinert) mit Vorher/Nachher-Vergleich
    - Regler fuer Stretching (HT-Stil), Saettigung, SCNR, Hintergrund
    - Histogramm-Anzeige
    - Speicherung in voller Aufloesung (WYSIWYG: gleiche Pipeline)
    """

    def __init__(self,
                 parent: tk.Tk,
                 result_getter: Optional[Callable[[], Optional[np.ndarray]]] = None):
        self.parent = parent
        self.result_getter = result_getter

        self.window = tk.Toplevel(parent)
        self.window.title("PixelNebula - Visuelle Bildnachbearbeitung")
        self.window.geometry("1180x820")
        self.window.minsize(980, 700)

        # Bilddaten
        self.source_path: Optional[str] = None
        self.full_image: Optional[np.ndarray] = None   # float32, normalisiert 0-1
        self.preview_base: Optional[np.ndarray] = None  # verkleinert
        self.is_rgb = False
        self.photo: Optional[ImageTk.PhotoImage] = None
        self.show_original = False
        self._update_job: Optional[str] = None

        self._create_variables()
        self._build_ui()

    # ==================== UI ====================

    def _create_variables(self):
        self.sliders = {}
        self.method_var = tk.StringVar(value='histogram')
        self.black_var = tk.DoubleVar(value=0.0)
        self.midtones_var = tk.DoubleVar(value=0.5)
        self.white_var = tk.DoubleVar(value=1.0)
        self.factor_var = tk.DoubleVar(value=10.0)
        self.gamma_var = tk.DoubleVar(value=2.2)
        self.saturation_var = tk.DoubleVar(value=1.0)
        self.scnr_var = tk.DoubleVar(value=0.0)
        self.bg_neutral_var = tk.BooleanVar(value=False)
        self.bg_extract_var = tk.BooleanVar(value=False)
        self.bg_strength_var = tk.DoubleVar(value=1.0)
        self.bg_scale_var = tk.IntVar(value=50)
        self.status_var = tk.StringVar(value="Kein Bild geladen")

    def _build_ui(self):
        # Toolbar
        toolbar = ttk.Frame(self.window, padding="5")
        toolbar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(toolbar, text="Bild laden...",
                   command=self._load_from_file).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Stacking-Ergebnis laden",
                   command=self._load_from_result).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Speichern...",
                   command=self._save).pack(side=tk.LEFT, padx=2)
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=8, fill=tk.Y)
        self.toggle_button = ttk.Button(toolbar, text="Vorher zeigen",
                                        command=self._toggle_before_after)
        self.toggle_button.pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Zurücksetzen",
                   command=self._reset).pack(side=tk.LEFT, padx=2)

        # Hauptbereich
        main = ttk.Frame(self.window, padding="5")
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Links: Vorschau + Histogramm
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.image_label = tk.Label(left, background="#202020")
        self.image_label.pack(side=tk.TOP, padx=5, pady=5)

        hist_frame = ttk.LabelFrame(left, text="Histogramm (Luminanz, log)", padding="3")
        hist_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        self.hist_canvas = tk.Canvas(hist_frame, width=HISTOGRAM_WIDTH,
                                     height=HISTOGRAM_HEIGHT, background="#181818",
                                     highlightthickness=0)
        self.hist_canvas.pack()

        # Rechts: Regler
        right = ttk.Frame(main, padding="5")
        right.pack(side=tk.LEFT, fill=tk.Y)

        self._build_controls(right)

        # Statuszeile
        ttk.Label(self.window, textvariable=self.status_var,
                  foreground="gray").pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=4)

    def _build_controls(self, parent):
        row = 0

        # === Stretching ===
        stretch_frame = ttk.LabelFrame(parent, text="Stretching", padding="8")
        stretch_frame.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=(0, 8))
        row += 1

        ttk.Label(stretch_frame, text="Methode:").grid(row=0, column=0, sticky=tk.W)
        self.method_combo = ttk.Combobox(
            stretch_frame, textvariable=self.method_var, state="readonly", width=12,
            values=["histogram", "arcsinh", "gamma", "linear", "none"])
        self.method_combo.grid(row=0, column=1, sticky=tk.W, padx=(5, 0))
        self.method_combo.bind("<<ComboboxSelected>>", lambda e: self._schedule_update())

        ttk.Button(stretch_frame, text="Auto",
                   command=self._auto_stretch).grid(row=0, column=2, padx=(8, 0))

        self._add_slider(stretch_frame, 1, "Schwarzpunkt", self.black_var, 0.0, 0.5, 0.001)
        self._add_slider(stretch_frame, 2, "Mitteltone", self.midtones_var, 0.05, 0.95, 0.01)
        self._add_slider(stretch_frame, 3, "Weißpunkt", self.white_var, 0.5, 1.0, 0.001)
        self._add_slider(stretch_frame, 4, "Stretch-Faktor", self.factor_var, 1.0, 100.0, 1.0)
        self._add_slider(stretch_frame, 5, "Gamma", self.gamma_var, 0.5, 5.0, 0.1)

        # === Farbe ===
        color_frame = ttk.LabelFrame(parent, text="Farbe (nur RGB)", padding="8")
        color_frame.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=(0, 8))
        row += 1

        self._add_slider(color_frame, 0, "Sättigung", self.saturation_var, 0.0, 3.0, 0.05)
        self._add_slider(color_frame, 1, "SCNR (Grün)", self.scnr_var, 0.0, 1.0, 0.05)
        self.bg_neutral_check = ttk.Checkbutton(
            color_frame, text="Hintergrund neutralisieren",
            variable=self.bg_neutral_var, command=self._schedule_update)
        self.bg_neutral_check.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))

        self.color_widgets = [self.saturation_var, self.scnr_var]

        # === Hintergrund ===
        bg_frame = ttk.LabelFrame(parent, text="Hintergrund", padding="8")
        bg_frame.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=(0, 8))
        row += 1

        ttk.Checkbutton(bg_frame, text="Gradienten entfernen",
                        variable=self.bg_extract_var,
                        command=self._schedule_update).grid(row=0, column=0, columnspan=2, sticky=tk.W)
        self._add_slider(bg_frame, 1, "Stärke", self.bg_strength_var, 0.0, 1.0, 0.05)

        ttk.Label(bg_frame, text="Strukturgröße:").grid(row=2, column=0, sticky=tk.W, pady=(4, 0))
        bg_scale_spin = ttk.Spinbox(bg_frame, from_=10, to=300, increment=10,
                                    textvariable=self.bg_scale_var, width=8,
                                    command=self._schedule_update)
        bg_scale_spin.grid(row=2, column=1, sticky=tk.W, padx=(5, 0))
        bg_scale_spin.bind("<FocusOut>", lambda e: self._schedule_update())
        bg_scale_spin.bind("<Return>", lambda e: self._schedule_update())

    def _add_slider(self, parent, row: int, label: str, var: tk.DoubleVar,
                    from_: float, to: float, resolution: float):
        ttk.Label(parent, text=f"{label}:").grid(row=row, column=0, sticky=tk.W, pady=(4, 0))
        scale = tk.Scale(parent, from_=from_, to=to, resolution=resolution,
                         orient=tk.HORIZONTAL, variable=var,
                         command=lambda v: self._schedule_update(),
                         showvalue=True, length=220, sliderlength=15)
        scale.grid(row=row, column=1, sticky=(tk.W, tk.E), padx=(5, 0), pady=(4, 0))
        self.sliders[label] = scale
        return scale

    # ==================== BILD LADEN ====================

    def _load_from_file(self):
        raw_filters = " ".join(f"*{ext}" for ext in RawLoader.get_raw_extensions())
        filepath = filedialog.askopenfilename(
            parent=self.window,
            title="Bild laden",
            filetypes=[
                ("Alle unterstützten", f"*.fits *.fit *.fts *.tiff *.tif *.png *.jpg *.jpeg *.bmp {raw_filters}"),
                ("FITS", "*.fits *.fit *.fts"),
                ("TIFF", "*.tiff *.tif"),
                ("PNG", "*.png"),
                ("RAW", raw_filters),
                ("Alle Dateien", "*.*"),
            ]
        )
        if not filepath:
            return

        try:
            self.window.config(cursor="watch")
            self.window.update()

            if RawLoader.is_raw_file(filepath) and RAWPY_AVAILABLE:
                data, _ = RawLoader.load_raw(filepath)
            else:
                data, _ = ImageLoader.load_image(filepath)

            self._set_image(data, source_path=filepath)
        except Exception as e:
            messagebox.showerror("Fehler", f"Bild konnte nicht geladen werden:\n{e}",
                                 parent=self.window)
        finally:
            self.window.config(cursor="")

    def _load_from_result(self):
        if self.result_getter is None:
            messagebox.showinfo("Kein Ergebnis", "Kein Stacking-Ergebnis verfügbar.",
                                parent=self.window)
            return

        result = self.result_getter()
        if result is None:
            messagebox.showinfo("Kein Ergebnis",
                                "Noch kein Stacking-Ergebnis vorhanden.\n"
                                "Führen Sie zuerst ein Stacking durch.",
                                parent=self.window)
            return

        self._set_image(result, source_path=None)

    def _set_image(self, data: np.ndarray, source_path: Optional[str]):
        img = np.asarray(data, dtype=np.float32)

        # RGB oder Graustufen?
        self.is_rgb = len(img.shape) == 3 and img.shape[2] == 3
        if len(img.shape) == 3 and not self.is_rgb:
            img = np.mean(img, axis=2)

        # Normalisieren auf 0-1 (robust ueber 99.95-Percentile)
        if self.is_rgb:
            lum = np.mean(img, axis=2)
        else:
            lum = img
        norm = float(np.percentile(lum, 99.95))
        if norm < 1e-10:
            norm = float(lum.max())
        if norm < 1e-10:
            norm = 1.0

        self.full_image = img / norm
        self.source_path = source_path

        # Vorschau verkleinern
        h, w = self.full_image.shape[:2]
        scale = min(1.0, PREVIEW_MAX_SIZE / max(h, w))
        if scale < 1.0:
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            if self.is_rgb:
                self.preview_base = cv2.resize(self.full_image, (new_w, new_h),
                                               interpolation=cv2.INTER_AREA)
            else:
                self.preview_base = cv2.resize(self.full_image, (new_w, new_h),
                                               interpolation=cv2.INTER_AREA)
        else:
            self.preview_base = self.full_image.copy()

        # Farb-Regler bei Graustufen deaktivieren
        state = tk.NORMAL if self.is_rgb else tk.DISABLED
        for label in ("Sättigung", "SCNR (Grün)"):
            if label in self.sliders:
                self.sliders[label].config(state=state)
        self.bg_neutral_check.config(state=state)

        # Info
        mode = "RGB" if self.is_rgb else "Graustufen"
        name = Path(source_path).name if source_path else "Stacking-Ergebnis"
        self.status_var.set(f"{name} | {w}x{h} px | {mode}")

        self.show_original = False
        self.toggle_button.config(text="Vorher zeigen")
        self._render()

    # ==================== RENDERING ====================

    def _collect_adjustments(self) -> VisualAdjustments:
        return VisualAdjustments(
            stretch_method=self.method_var.get(),
            black_point=self.black_var.get(),
            white_point=self.white_var.get(),
            midtones=self.midtones_var.get(),
            stretch_factor=self.factor_var.get(),
            gamma=self.gamma_var.get(),
            saturation=self.saturation_var.get(),
            scnr=self.scnr_var.get(),
            background_neutralize=self.bg_neutral_var.get(),
            background_extract=self.bg_extract_var.get(),
            background_strength=self.bg_strength_var.get(),
            background_scale=self.bg_scale_var.get(),
        )

    def _schedule_update(self):
        """Entprellt Slider-Aenderungen (120 ms)"""
        if self._update_job is not None:
            try:
                self.window.after_cancel(self._update_job)
            except Exception:
                pass
        self._update_job = self.window.after(120, self._render)

    def _render(self):
        self._update_job = None
        if self.preview_base is None:
            return

        if self.show_original:
            # Vorher: feste, milde Auto-Stretch-Ansicht des Originals
            display = self._auto_view(self.preview_base)
        else:
            adj = self._collect_adjustments()
            display = apply_visual(self.preview_base, adj)

        self._show_array(display)
        self._draw_histogram(display)

    @staticmethod
    def _auto_view(img: np.ndarray) -> np.ndarray:
        """Feste Percentile-Stretch-Ansicht (fuer Vorher-Ansicht)"""
        out = img.astype(np.float32).copy()
        if len(out.shape) == 3:
            for c in range(out.shape[2]):
                lo, hi = np.percentile(out[:, :, c], (0.5, 99.5))
                out[:, :, c] = np.clip((out[:, :, c] - lo) / (hi - lo + 1e-10), 0, 1)
        else:
            lo, hi = np.percentile(out, (0.5, 99.5))
            out = np.clip((out - lo) / (hi - lo + 1e-10), 0, 1)
        return out

    def _show_array(self, img: np.ndarray):
        data = np.clip(img, 0, 1)
        if len(data.shape) == 3:
            uint8 = (data * 255).astype(np.uint8)
        else:
            uint8 = (data * 255).astype(np.uint8)

        pil = Image.fromarray(uint8)
        self.photo = ImageTk.PhotoImage(pil)
        self.image_label.config(image=self.photo, width=pil.width, height=pil.height)

    def _draw_histogram(self, img: np.ndarray):
        canvas = self.hist_canvas
        canvas.delete("all")

        if len(img.shape) == 3:
            lum = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2])
        else:
            lum = img

        data = np.clip(lum, 0, 1)
        hist, _ = np.histogram(data, bins=256, range=(0, 1))
        hist = hist.astype(np.float64)

        max_count = hist.max()
        if max_count <= 0:
            return

        # Log-Skala
        log_hist = np.log1p(hist) / np.log1p(max_count)

        bar_w = HISTOGRAM_WIDTH / 256.0
        for i in range(256):
            h = log_hist[i] * (HISTOGRAM_HEIGHT - 4)
            if h <= 0:
                continue
            x0 = i * bar_w
            shade = int(60 + 150 * (i / 255.0))
            color = f"#{shade:02x}{shade:02x}{shade:02x}"
            canvas.create_rectangle(x0, HISTOGRAM_HEIGHT - h, x0 + bar_w,
                                    HISTOGRAM_HEIGHT, fill=color, outline="")

    # ==================== AKTIONEN ====================

    def _toggle_before_after(self):
        self.show_original = not self.show_original
        self.toggle_button.config(
            text="Nachher zeigen" if self.show_original else "Vorher zeigen"
        )
        self._render()

    def _auto_stretch(self):
        """Auto-Stretch wie PixInsight STF: Schwarzpunkt auf Hintergrund-Median"""
        if self.preview_base is None:
            return

        if self.is_rgb:
            lum = np.mean(self.preview_base, axis=2)
        else:
            lum = self.preview_base

        median = float(np.median(lum))
        self.black_var.set(round(float(np.clip(median, 0, 0.5)), 4))
        self.white_var.set(1.0)
        self.midtones_var.set(0.5)
        self.method_var.set('histogram')
        self._schedule_update()

    def _reset(self):
        self.method_var.set('histogram')
        self.black_var.set(0.0)
        self.midtones_var.set(0.5)
        self.white_var.set(1.0)
        self.factor_var.set(10.0)
        self.gamma_var.set(2.2)
        self.saturation_var.set(1.0)
        self.scnr_var.set(0.0)
        self.bg_neutral_var.set(False)
        self.bg_extract_var.set(False)
        self.bg_strength_var.set(1.0)
        self.bg_scale_var.set(50)
        self.show_original = False
        self.toggle_button.config(text="Vorher zeigen")
        self._render()

    def _save(self):
        if self.full_image is None:
            messagebox.showwarning("Kein Bild", "Bitte laden Sie zuerst ein Bild.",
                                   parent=self.window)
            return

        filepath = filedialog.asksaveasfilename(
            parent=self.window,
            title="Bearbeitetes Bild speichern",
            defaultextension=".tiff",
            filetypes=[
                ("TIFF (16-bit)", "*.tiff"),
                ("PNG", "*.png"),
                ("FITS", "*.fits"),
            ]
        )
        if not filepath:
            return

        try:
            self.window.config(cursor="watch")
            self.status_var.set("Wende Bearbeitung in voller Auflösung an...")
            self.window.update()

            adj = self._collect_adjustments()
            processed = apply_visual(self.full_image, adj)

            self.status_var.set("Speichere...")
            self.window.update()

            ext = Path(filepath).suffix.lower()
            self._save_array(processed, filepath, ext)

            self.status_var.set(f"Gespeichert: {filepath}")
            messagebox.showinfo("Gespeichert", f"Bild gespeichert:\n{filepath}",
                                parent=self.window)
        except Exception as e:
            messagebox.showerror("Fehler", f"Speichern fehlgeschlagen:\n{e}",
                                 parent=self.window)
        finally:
            self.window.config(cursor="")

    def _save_array(self, img: np.ndarray, filepath: str, ext: str):
        data = np.clip(img, 0, 1)
        is_rgb = len(data.shape) == 3 and data.shape[2] == 3

        if ext in ('.tiff', '.tif', '.png'):
            # OpenCV unterstützt 16-bit RGB (PIL nicht); RGB -> BGR konvertieren
            if ext in ('.tiff', '.tif'):
                out = (data * 65535).astype(np.uint16)
            else:
                out = (data * 255).astype(np.uint8)
            if is_rgb:
                out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(filepath, out)
            if not success:
                raise IOError(f"cv2.imwrite fehlgeschlagen: {filepath}")
        elif ext in ('.fits', '.fit', '.fts'):
            from astropy.io import fits
            if is_rgb:
                raise ValueError("FITS-Export nur fuer Graustufen-Bilder verfügbar")
            hdu = fits.PrimaryHDU((data * 65535).astype(np.uint16))
            hdu.writeto(filepath, overwrite=True)
        else:
            raise ValueError(f"Nicht unterstuetztes Format: {ext}")
