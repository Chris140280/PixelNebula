"""
Astro Toolbox GUI (CustomTkinter)
Umfangreicher Astro-Bildbearbeitungs-Werkzeugkasten mit Live-Vorschau
und Ebenen-System (jeder Bearbeitungsschritt ist eine Ebene mit
Sichtbarkeit, Deckkraft und frei verschiebbarer Reihenfolge)

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import math
import threading
import queue
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any, Tuple

import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk

from core.astro_tools import ASTRO_FILTERS

# Astro-Filter: Anzeige-Labels -> Schluessel in ASTRO_FILTERS
ASTRO_FILTER_LABELS: List[str] = [f["label"] for f in ASTRO_FILTERS.values()]
_FILTER_LABEL_TO_KEY: Dict[str, str] = {
    f["label"]: k for k, f in ASTRO_FILTERS.items()
}

# Farb-Presets fuer das Einfaerb-Werkzeug
COLOR_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "Ha-Rot": (1.0, 0.18, 0.12),
    "OIII-Türkis": (0.25, 0.90, 0.85),
    "SII-Tiefrot": (0.95, 0.12, 0.06),
    "Hβ-Blau": (0.35, 0.55, 1.0),
    "Gold": (1.0, 0.75, 0.35),
    "Violett": (0.60, 0.30, 1.0),
    "Weiß": (1.0, 1.0, 1.0),
}
COLOR_PRESET_LABELS: List[str] = ["Benutzerdefiniert"] + list(COLOR_PRESETS.keys())

COLORIZE_MODES: List[str] = [
    "Tint (Lum × Farbe)", "Multiplikativ (Farbstich)", "Duotone (Gradient)",
]
_COLORIZE_MODE_MAP: Dict[str, str] = {
    "Tint (Lum × Farbe)": "tint",
    "Multiplikativ (Farbstich)": "multiply",
    "Duotone (Gradient)": "duotone",
}

# Selektive Masken: verfuegbare Masken-Quellen
MASK_SOURCE_LABELS: List[str] = ["Sterne", "Helligkeit", "Manuell"]

# Werkzeuge, die eine selektive Maske unterstuetzen (Farbwerkzeuge + HDR/Kurven)
MASKABLE_TOOLS: set = {
    "astro_filter", "channel_mixer", "colorize", "saturation",
    "scnr", "neutralize", "hdr", "curves",
}

# Zusaetzlicher Parameter-Block fuer maskenfaehige Werkzeuge
MASK_PARAMS: List[Tuple] = [
    ("use_mask", "Selektive Maske anwenden", "check", False),
    ("mask_source", "Masken-Quelle (Konfiguration über 'Masken...')",
     "option", MASK_SOURCE_LABELS, "Sterne"),
    ("mask_invert", "Maske invertieren (nur außerhalb wirken)", "check", False),
]


# ==================== Werkzeug-Registry ====================
# param-Typen: ("key", "Label", "slider", min, max, default, is_int)
#              ("key", "Label", "option", [werte], default)
#              ("key", "Label", "check", default)

TOOLS: List[Dict[str, Any]] = [
    {"id": "gradient", "name": "Hintergrund / Gradienten", "params": [
        ("method", "Methode", "option", ["median", "gaussian", "polynomial"], "median"),
        ("scale", "Strukturgröße (px)", "slider", 10, 500, 50, True),
        ("degree", "Polynom-Grad", "slider", 1, 6, 3, True),
        ("mix", "Stärke (Mix)", "slider", 0.0, 1.0, 1.0, False),
    ]},
    {"id": "denoise", "name": "Rauschreduktion", "params": [
        ("method", "Methode", "option", ["nlm", "bilateral", "multiscale"], "nlm"),
        ("strength", "Stärke", "slider", 0.0, 1.0, 0.5, False),
    ]},
    {"id": "deconvolve", "name": "Deconvolution (Richardson-Lucy)", "params": [
        ("psf_mode", "PSF-Quelle", "option", ["Gauß", "Sterne (empirisch)"], "Gauß"),
        ("psf_sigma", "PSF Sigma (px)", "slider", 0.5, 6.0, 2.0, False),
        ("iterations", "Iterationen", "slider", 1, 50, 10, True),
    ]},
    {"id": "unsharp", "name": "Schärfen (Unsharp Mask)", "params": [
        ("radius", "Radius (px)", "slider", 0.5, 10.0, 2.0, False),
        ("amount", "Stärke", "slider", 0.0, 3.0, 1.0, False),
        ("protect", "Sterne schützen (Maske)", "check", True),
    ]},
    {"id": "clahe", "name": "Lokaler Kontrast (CLAHE)", "params": [
        ("clip_limit", "Clip Limit", "slider", 0.5, 10.0, 2.0, False),
        ("tiles", "Kacheln (Grid)", "slider", 2, 32, 8, True),
    ]},
    {"id": "stars", "name": "Sterne reduzieren", "params": [
        ("amount", "Stärke", "slider", 0.0, 1.0, 0.5, False),
        ("radius", "Maskenradius (px)", "slider", 4, 30, 10, True),
    ]},
    {"id": "astro_filter", "name": "Astro-Filter / Schmalband", "params": [
        ("filter", "Filter / Palette", "option", ASTRO_FILTER_LABELS, "Ha (rot)"),
        ("strength", "Stärke", "slider", 0.0, 1.0, 1.0, False),
    ]},
    {"id": "channel_mixer", "name": "Kanal-Mixer (RGB)", "params": [
        ("r_r", "Rot-Ausgang ← Rot-Eingang", "slider", 0.0, 2.0, 1.0, False),
        ("r_g", "Rot-Ausgang ← Grün-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("r_b", "Rot-Ausgang ← Blau-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("g_r", "Grün-Ausgang ← Rot-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("g_g", "Grün-Ausgang ← Grün-Eingang", "slider", 0.0, 2.0, 1.0, False),
        ("g_b", "Grün-Ausgang ← Blau-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("b_r", "Blau-Ausgang ← Rot-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("b_g", "Blau-Ausgang ← Grün-Eingang", "slider", 0.0, 2.0, 0.0, False),
        ("b_b", "Blau-Ausgang ← Blau-Eingang", "slider", 0.0, 2.0, 1.0, False),
        ("mix", "Stärke (Mix)", "slider", 0.0, 1.0, 1.0, False),
    ]},
    {"id": "colorize", "name": "Einfärben (Farbe)", "params": [
        ("color", "Farbe", "option", COLOR_PRESET_LABELS, "Benutzerdefiniert"),
        ("cr", "Eigene Farbe: Rot", "slider", 0.0, 1.0, 1.0, False),
        ("cg", "Eigene Farbe: Grün", "slider", 0.0, 1.0, 0.4, False),
        ("cb", "Eigene Farbe: Blau", "slider", 0.0, 1.0, 0.15, False),
        ("mode", "Modus", "option", COLORIZE_MODES, COLORIZE_MODES[0]),
        ("strength", "Stärke", "slider", 0.0, 1.0, 1.0, False),
    ]},
    {"id": "saturation", "name": "Farbsättigung (RGB)", "params": [
        ("factor", "Faktor", "slider", 0.0, 3.0, 1.0, False),
    ]},
    {"id": "scnr", "name": "SCNR Grünreduktion (RGB)", "params": [
        ("amount", "Stärke", "slider", 0.0, 1.0, 0.5, False),
    ]},
    {"id": "neutralize", "name": "Hintergrund neutralisieren (RGB)", "params": [
        ("percentile", "Hintergrund-Percentile", "slider", 5, 50, 30, True),
    ]},
    {"id": "pcc", "name": "Photometrische Farbkalibrierung (PCC)", "params": [
        ("r_gain", "Rot-Verstärkung", "slider", 0.1, 3.0, 1.0, False),
        ("g_gain", "Grün-Verstärkung", "slider", 0.1, 3.0, 1.0, False),
        ("b_gain", "Blau-Verstärkung", "slider", 0.1, 3.0, 1.0, False),
        ("mix", "Stärke (Mix)", "slider", 0.0, 1.0, 1.0, False),
    ]},
    {"id": "hdr", "name": "HDR (Dynamikkompression)", "params": [
        ("strength", "Stärke", "slider", 0.0, 1.0, 0.5, False),
        ("scale", "Strukturgröße (px)", "slider", 8, 256, 32, True),
    ]},
    {"id": "curves", "name": "Kurven", "params": [
        ("shadows", "Schatten (bei 25%)", "slider", 0.0, 0.5, 0.25, False),
        ("midtones", "Mitteltöne (bei 50%)", "slider", 0.0, 1.0, 0.5, False),
        ("highlights", "Lichter (bei 75%)", "slider", 0.5, 1.0, 0.75, False),
    ]},
    {"id": "stretch_ht", "name": "Stretch (Histogramm / HT)", "params": [
        ("black", "Schwarzpunkt", "slider", 0.0, 0.5, 0.0, False),
        ("mid", "Mittelton", "slider", 0.05, 0.95, 0.5, False),
        ("white", "Weißpunkt", "slider", 0.5, 1.0, 1.0, False),
    ]},
    {"id": "stretch_asinh", "name": "Stretch (Arcsinh)", "params": [
        ("black", "Schwarzpunkt", "slider", 0.0, 0.5, 0.0, False),
        ("factor", "Stretch-Faktor", "slider", 1.0, 100.0, 10.0, False),
    ]},
    {"id": "resize", "name": "Größe ändern (Resize)", "params": [
        ("percent", "Skalierung (%)", "slider", 10, 400, 100, True),
        ("method", "Interpolation", "option",
         ["lanczos", "bicubic", "bilinear", "nearest"], "lanczos"),
    ]},
]

# Masken-Parameter an die maskenfaehigen Werkzeuge anhaengen
for _t in TOOLS:
    if _t["id"] in MASKABLE_TOOLS:
        _t["params"] = list(_t["params"]) + list(MASK_PARAMS)

# Feste Pipeline-Reihenfolge (unabhängig von der Auswahlreihenfolge)
PIPELINE_ORDER = [
    "gradient", "denoise", "deconvolve", "unsharp", "clahe", "stars",
    "astro_filter", "channel_mixer", "colorize",
    "saturation", "scnr", "neutralize", "pcc", "hdr",
    "curves", "stretch_ht", "stretch_asinh", "resize",
]

PREVIEW_MAX_SIZE = 820

_TOOL_NAMES: Dict[str, str] = {t["id"]: t["name"] for t in TOOLS}
_NAME_TO_ID: Dict[str, str] = {t["name"]: t["id"] for t in TOOLS}


class AstroToolboxWindow:
    """Astro-Bildbearbeitungs-Werkzeugkasten mit Live-Vorschau und Ebenen-
    System (nicht-destruktiv): Jede Ebene ist ein Bearbeitungsschritt mit
    Sichtbarkeit, Deckkraft und frei verschiebbarer Position im Stack."""

    def __init__(self, master, result_getter: Optional[Callable] = None,
                 status_callback: Optional[Callable[[str], None]] = None):
        self.master = master
        self.result_getter = result_getter
        self.status_callback = status_callback or (lambda msg: None)

        self.window = ctk.CTkToplevel(master)
        self.window.title("PixelNebula — Astro-Werkzeugkasten")
        self.window.geometry("1500x900")
        self.window.minsize(1200, 750)

        # Bildzustand
        self.original: Optional[np.ndarray] = None      # Original (full-res)
        self.working: Optional[np.ndarray] = None       # Aktueller Stand (full-res)
        self.preview_source: Optional[np.ndarray] = None  # Verkleinerte Arbeitskopie
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._preview_job: Optional[str] = None
        self._busy = False

        # Astrometrie (Plate Solving)
        self.wcs_solution = None          # SolveResult mit WCS (fuer FITS-Export)
        self._gaia_catalog = None         # geladener GaiaCatalog (Cache)
        self._gaia_catalog_path = ""      # letzter Katalogpfad
        self._ps_dialog = None            # offener Plate-Solve-Dialog

        # Weitere Dialoge & Annotationen
        self.current_file_path = ""       # Pfad der zuletzt geladenen Datei
        self._fits_dialog = None          # offener FITS-Header-Browser
        self._pcc_dialog = None           # offener PCC-Dialog
        self._annotations_enabled = False # Objekt-Annotationen in der Vorschau

        # Selektive Masken (Plain-Dict/Array -> worker-threadsicher)
        self.mask_config: Dict[str, Any] = {
            "star_radius": 10.0,     # px, bezogen auf das Vollbild
            "star_softness": 2.0,    # px, bezogen auf das Vollbild
            "bright_lo": 0.60,       # Luminanz-Untergrenze (0..1)
            "bright_hi": 0.90,       # Luminanz-Obergrenze (0..1)
            "manual_soft": 2.0,      # Weichzeichner px, bezogen auf Vollbild
        }
        self.user_mask: Optional[np.ndarray] = None  # manuell gezeichnete Maske
        self._mask_dialog = None      # offener Masken-Dialog

        # Generationszaehler: verwirft Ergebnisse von Workern, die auf einem
        # zwischenzeitlich ersetzten Bild liefen (Bildwechsel waehrend
        # Bake/Save/Vorschau). Wird in _set_image/_reset/_finish_bake erhoeht.
        self._generation = 0
        self._preview_dirty = False
        self._preview_retries = 0

        # Werkzeug-Zustand
        self.enabled: Dict[str, bool] = {t["id"]: False for t in TOOLS}
        self.params: Dict[str, Dict[str, Any]] = {}
        self.param_vars: Dict[str, Dict[str, tk.Variable]] = {}
        self._enable_vars: Dict[str, tk.BooleanVar] = {}
        for t in TOOLS:
            tid = t["id"]
            self.params[tid] = {}
            self.param_vars[tid] = {}
            self._enable_vars[tid] = tk.BooleanVar(value=False)
            for p in t["params"]:
                key, label, ptype = p[0], p[1], p[2]
                if ptype == "slider":
                    default = p[5]
                    var = tk.DoubleVar(value=default)
                elif ptype == "option":
                    default = p[4]
                    var = tk.StringVar(value=default)
                else:  # check
                    default = p[3]
                    var = tk.BooleanVar(value=default)
                self.params[tid][key] = default
                self.param_vars[tid][key] = var

        # Ebenen-Stack: Reihenfolge = Abarbeitung von unten (Index 0) nach oben
        self.layers: List[str] = list(PIPELINE_ORDER)
        self.opacity_vars: Dict[str, tk.DoubleVar] = {
            t["id"]: tk.DoubleVar(value=1.0) for t in TOOLS
        }

        self.selected_tool: Optional[str] = None
        self._tool_buttons: Dict[str, ctk.CTkButton] = {}
        self._enable_cbs: Dict[str, ctk.CTkCheckBox] = {}
        self._opacity_labels: Dict[str, ctk.CTkLabel] = {}

        # Thread-sichere Ergebnis-Queue (Worker-Threads duerfen KEINE
        # Tk-Aufrufe machen; das Hauptfenster pollt diese Queue)
        self._result_queue: queue.Queue = queue.Queue()
        self._poll_after_id: Optional[str] = None

        self._build_ui()

        # Ergebnis aus dem Stacking übernehmen, falls vorhanden
        if self.result_getter is not None:
            try:
                result = self.result_getter()
                if result is not None:
                    self._set_image(np.asarray(result, dtype=np.float32), "Stacking-Ergebnis")
            except Exception:
                pass

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.window.after(100, self._poll_results)

    def _on_close(self):
        """Fenster schließen: Polling stoppen und zerstören"""
        if self._poll_after_id is not None:
            try:
                self.window.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None
        self.window.destroy()

    def _poll_results(self):
        """Pollt die Ergebnis-Queue der Worker-Threads (nur Main-Thread!).
        Eine fehlerhafte Message darf das Polling nicht beenden (sonst
        friert die UI ein, _busy bliebe True) — deshalb wird immer neu
        geplant. Zusatzangaben (Generation, Notiz) sind optional."""
        try:
            while True:
                msg = self._result_queue.get_nowait()
                kind = msg[0]
                if kind == "preview":
                    self._finish_preview(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "preview_error":
                    self._preview_error(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "bake":
                    self._finish_bake(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "bake_error":
                    self._bake_error(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "save":
                    self._finish_save(msg[1], msg[2],
                                      msg[3] if len(msg) > 3 else None,
                                      msg[4] if len(msg) > 4 else "")
                elif kind == "save_error":
                    self._save_error(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "stars":
                    self.star_info_var.set(msg[1])
                elif kind == "auto":
                    self._finish_auto(msg[1], msg[2] if len(msg) > 2 else None)
                elif kind == "auto_error":
                    self._auto_error(msg[1], msg[2] if len(msg) > 2 else None)
        except queue.Empty:
            pass
        except Exception:
            pass  # einzelne fehlerhafte Message nicht fatal
        try:
            self._poll_after_id = self.window.after(100, self._poll_results)
        except Exception:
            pass

    # ==================== UI ====================

    def _build_ui(self):
        self.window.grid_columnconfigure(1, weight=1)
        self.window.grid_rowconfigure(1, weight=1)

        # === Top-Toolbar ===
        toolbar = ctk.CTkFrame(self.window, height=50, corner_radius=0)
        toolbar.grid(row=0, column=0, columnspan=3, sticky="ew")
        toolbar.grid_propagate(False)

        ctk.CTkLabel(toolbar, text="Astro-Werkzeugkasten",
                     font=ctk.CTkFont(size=17, weight="bold")).pack(side="left", padx=(14, 16))

        ctk.CTkButton(toolbar, text="Bild laden...", width=110,
                      command=self._load_image_dialog).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Ergebnis laden", width=115,
                      command=self._load_result).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Zurücksetzen", width=105,
                      command=self._reset).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Übernehmen", width=105,
                      command=self._apply_bake,
                      fg_color="#1f6aa5", hover_color="#2a7ab5").pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Speichern...", width=105,
                      command=self._save_dialog,
                      fg_color="#2e7d4f", hover_color="#3a9160").pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Plate Solving...", width=125,
                      command=self._open_platesolve).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="PCC...", width=80,
                      command=self._open_pcc).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="FITS-Header...", width=110,
                      command=self._open_fits_header).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Automatik", width=95,
                      command=self._auto_process,
                      fg_color="#7b4fa8", hover_color="#8f5fbd").pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Masken...", width=95,
                      command=self._open_mask_dialog,
                      fg_color="#a5521f", hover_color="#b5621f").pack(side="left", padx=3)

        self.info_var = tk.StringVar(value="Kein Bild geladen")
        ctk.CTkButton(toolbar, text="Hilfe", width=60,
                      command=self._show_help).pack(side="right", padx=6)
        ctk.CTkLabel(toolbar, textvariable=self.info_var, text_color="gray").pack(side="right", padx=14)

        # === Linke Ebenenliste ===
        left = ctk.CTkFrame(self.window, width=300, corner_radius=0)
        left.grid(row=1, column=0, sticky="nsw")
        left.grid_propagate(False)
        left.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(left, text="Ebenen (oben = zuletzt)",
                     font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(14, 6))

        self.tool_list = ctk.CTkScrollableFrame(left, corner_radius=0, fg_color="transparent")
        self.tool_list.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        actions = ctk.CTkFrame(left, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 6))
        ctk.CTkButton(actions, text="▲ Höher", width=80, height=28,
                      command=lambda: self._move_layer(1)).pack(side="left", padx=2)
        ctk.CTkButton(actions, text="▼ Tiefer", width=80, height=28,
                      command=lambda: self._move_layer(-1)).pack(side="left", padx=2)
        ctk.CTkButton(actions, text="Entfernen", width=80, height=28,
                      command=self._remove_layer).pack(side="left", padx=2)

        self._add_var = tk.StringVar(value="Ebene hinzufügen...")
        self._add_menu = ctk.CTkOptionMenu(
            left, variable=self._add_var, values=["Ebene hinzufügen..."],
            command=self._add_layer_command, height=28)
        self._add_menu.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 6))

        # Stern-Info Button
        ctk.CTkButton(left, text="Sterne analysieren (FWHM)", height=32,
                      command=self._analyze_stars).grid(
            row=4, column=0, sticky="ew", padx=14, pady=(0, 6))
        self.star_info_var = tk.StringVar(value="")
        ctk.CTkLabel(left, textvariable=self.star_info_var, text_color="gray",
                     wraplength=270, justify="left").grid(
            row=5, column=0, sticky="w", padx=14, pady=(0, 10))

        # === Mitte: Vorschau + Histogramm ===
        center = ctk.CTkFrame(self.window, corner_radius=0, fg_color="transparent")
        center.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)
        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=1)

        self.preview_frame = ctk.CTkFrame(center, corner_radius=8, fg_color="#161616")
        self.preview_frame.grid(row=0, column=0, sticky="nsew")
        self.preview_label = tk.Label(self.preview_frame, bg="#161616",
                                      borderwidth=0, highlightthickness=0,
                                      text="Kein Bild — oben 'Bild laden...' oder 'Ergebnis laden'",
                                      fg="#888888", font=("Segoe UI", 13))
        self.preview_label.pack(expand=True)

        # Histogramm
        hist_frame = ctk.CTkFrame(center, height=150, corner_radius=8)
        hist_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        hist_frame.grid_propagate(False)
        ctk.CTkLabel(hist_frame, text="Histogramm", font=ctk.CTkFont(size=12, weight="bold")).pack(
            anchor="w", padx=10, pady=(6, 0))
        self.hist_canvas = tk.Canvas(hist_frame, bg="#161616", height=110,
                                     highlightthickness=0, borderwidth=0)
        self.hist_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Vorher/Nachher
        view_row = ctk.CTkFrame(center, fg_color="transparent")
        view_row.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.show_original_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(view_row, text="Original anzeigen (Vorher)",
                        variable=self.show_original_var,
                        command=self._schedule_preview).pack(side="left")
        self.annotations_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(view_row, text="Annotationen (nach Plate Solve)",
                        variable=self.annotations_var,
                        command=self._on_annotations_toggled).pack(side="left", padx=(18, 0))
        ctk.CTkLabel(view_row, text="Änderungen erscheinen nach kurzer Verzögerung in der Vorschau",
                     text_color="gray").pack(side="right")

        # === Rechts: Parameter ===
        right = ctk.CTkFrame(self.window, width=330, corner_radius=0)
        right.grid(row=1, column=2, sticky="nsw", padx=(0, 6))
        right.grid_propagate(False)
        right.grid_rowconfigure(1, weight=1)

        self.param_title_var = tk.StringVar(value="Werkzeug wählen")
        ctk.CTkLabel(right, textvariable=self.param_title_var,
                     font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(14, 6))

        self.param_panel = ctk.CTkScrollableFrame(right, corner_radius=0, fg_color="transparent")
        self.param_panel.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        self._rebuild_layer_list()

    # ==================== Ebenen-Verwaltung & Parameter ====================

    def _rebuild_layer_list(self):
        """Baut die Ebenenliste neu auf (oben = zuletzt angewendet)."""
        for w in self.tool_list.winfo_children():
            w.destroy()
        self._tool_buttons = {}
        self._enable_cbs = {}
        self._opacity_labels = {}

        for tid in reversed(self.layers):
            row = ctk.CTkFrame(self.tool_list, fg_color="transparent")
            row.pack(fill="x", pady=2)

            var = self._enable_vars[tid]
            cb = ctk.CTkCheckBox(row, text="", variable=var, width=24,
                                 command=lambda tid=tid: self._on_tool_toggled(tid))
            cb.pack(side="left", padx=(0, 2))
            if var.get():
                cb.select()
            else:
                cb.deselect()
            self._enable_cbs[tid] = cb

            btn = ctk.CTkButton(
                row, text=_TOOL_NAMES.get(tid, tid), anchor="w", height=30,
                fg_color="transparent", hover_color="#3a3a3a", text_color="#e8e8e8",
                command=lambda tid=tid: self._select_tool(tid))
            btn.pack(side="left", fill="x", expand=True)
            self._tool_buttons[tid] = btn

            op_lbl = ctk.CTkLabel(
                row, text=f"{int(round(self._layer_opacity(tid) * 100))}%",
                width=42, text_color="gray")
            op_lbl.pack(side="right", padx=(4, 2))
            self._opacity_labels[tid] = op_lbl

        missing = [_TOOL_NAMES[tid] for tid in _TOOL_NAMES if tid not in self.layers]
        self._add_menu.configure(values=["Ebene hinzufügen..."] + missing)
        self._add_var.set("Ebene hinzufügen...")

        self._highlight_selected()

    def _highlight_selected(self):
        for key, btn in self._tool_buttons.items():
            if key == self.selected_tool:
                btn.configure(fg_color="#1f6aa5", hover_color="#1f6aa5")
            else:
                btn.configure(fg_color="transparent", hover_color="#3a3a3a")

    def _select_tool(self, tid: str):
        self.selected_tool = tid
        self._highlight_selected()
        self._build_param_panel(tid)

    def _move_layer(self, direction: int):
        """direction +1 = hoeher im Stack (zuletzt angewendet), -1 = tiefer."""
        tid = self.selected_tool
        if tid is None or tid not in self.layers:
            return
        idx = self.layers.index(tid)
        new_idx = idx + direction
        if new_idx < 0 or new_idx >= len(self.layers):
            return
        self.layers[idx], self.layers[new_idx] = self.layers[new_idx], self.layers[idx]
        self._rebuild_layer_list()
        self._build_param_panel(tid)  # Positionsanzeige aktualisieren
        self._schedule_preview()

    def _remove_layer(self):
        tid = self.selected_tool
        if tid is None or tid not in self.layers:
            return
        self.layers.remove(tid)
        # Entfernte Ebene auch deaktivieren — sonst wuerde sie bei leerer
        # Ebenenliste ueber den Pipeline-Fallback doch noch angewendet
        self.enabled[tid] = False
        var = getattr(self, "_enable_vars", {}).get(tid)
        if var is not None:
            try:
                var.set(False)
            except Exception:
                pass
        self.selected_tool = None
        self.param_title_var.set("Werkzeug wählen")
        for w in self.param_panel.winfo_children():
            w.destroy()
        self._rebuild_layer_list()
        self._schedule_preview()

    def _add_layer_command(self, choice: str):
        self._add_var.set("Ebene hinzufügen...")
        tid = _NAME_TO_ID.get(choice)
        if tid is None or tid in self.layers:
            return
        self.layers.append(tid)  # oben auf den Stack
        self._rebuild_layer_list()
        self._select_tool(tid)
        self._schedule_preview()

    def _add_opacity_slider(self, tid):
        row = ctk.CTkFrame(self.param_panel, fg_color="transparent")
        row.pack(fill="x", pady=5)
        ctk.CTkLabel(row, text="Deckkraft", anchor="w").pack(anchor="w")

        inner = ctk.CTkFrame(row, fg_color="transparent")
        inner.pack(fill="x")
        value_lbl = ctk.CTkLabel(inner, text="", width=60, anchor="e")
        value_lbl.pack(side="right")
        slider = ctk.CTkSlider(inner, from_=0.0, to=1.0)
        slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        var = self.opacity_vars[tid]
        slider.set(var.get())

        def fmt(v):
            return f"{int(round(v * 100))}%"

        def on_slide(v):
            var.set(float(v))
            value_lbl.configure(text=fmt(v))
            lbl = self._opacity_labels.get(tid)
            if lbl is not None:
                lbl.configure(text=fmt(v))
            self._schedule_preview()

        slider.configure(command=on_slide)
        value_lbl.configure(text=fmt(var.get()))

    def _build_param_panel(self, tid: str):
        for w in self.param_panel.winfo_children():
            w.destroy()

        tool = next(t for t in TOOLS if t["id"] == tid)
        self.param_title_var.set(tool["name"])

        if tid in self.layers:
            pos = self.layers.index(tid) + 1
            ctk.CTkLabel(self.param_panel,
                         text=f"Ebene {pos} von {len(self.layers)} (von unten nach oben)",
                         text_color="gray").pack(anchor="w", pady=(0, 4))

        enable_var = self._enable_vars[tid]
        cb = ctk.CTkCheckBox(self.param_panel, text="Ebene sichtbar",
                             variable=enable_var,
                             command=lambda: self._on_tool_toggled(tid))
        cb.pack(anchor="w", pady=(4, 6))
        if enable_var.get():
            cb.select()

        self._add_opacity_slider(tid)

        if tid == "resize":
            ctk.CTkLabel(self.param_panel,
                         text="Das Bild wird wirklich umgerechnet (Resampling).\n"
                              "Hinweis: Die Deckkraft dieser Ebene wird bei\n"
                              "Größenänderung ignoriert (Formwechsel).",
                         text_color="gray", justify="left").pack(anchor="w", pady=(0, 6))
        if tid in MASKABLE_TOOLS:
            ctk.CTkButton(self.param_panel, text="Masken konfigurieren...",
                          height=28, command=self._open_mask_dialog).pack(
                anchor="w", pady=(2, 6))

        for p in tool["params"]:
            key, label, ptype = p[0], p[1], p[2]
            var = self.param_vars[tid][key]

            if ptype == "slider":
                _, _, _, minv, maxv, default, is_int = p
                self._add_param_slider(tid, key, label, var, minv, maxv, is_int)
            elif ptype == "option":
                _, _, _, values, default = p
                self._add_param_option(tid, key, label, var, values)
            else:  # check
                _, _, _, default = p
                self._add_param_check(tid, key, label, var)

    def _on_tool_toggled(self, tid: str):
        self.enabled[tid] = self._enable_vars[tid].get()
        self._schedule_preview()

    def _add_param_slider(self, tid, key, label, var, minv, maxv, is_int):
        row = ctk.CTkFrame(self.param_panel, fg_color="transparent")
        row.pack(fill="x", pady=5)
        ctk.CTkLabel(row, text=label, anchor="w").pack(anchor="w")

        inner = ctk.CTkFrame(row, fg_color="transparent")
        inner.pack(fill="x")
        value_lbl = ctk.CTkLabel(inner, text="", width=60, anchor="e")
        value_lbl.pack(side="right")
        slider = ctk.CTkSlider(inner, from_=minv, to=maxv)
        slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        slider.set(var.get())

        def fmt(v):
            return str(int(round(v))) if is_int else f"{v:.2f}"

        def on_slide(v):
            var.set(int(round(v)) if is_int else float(v))
            self.params[tid][key] = var.get()
            value_lbl.configure(text=fmt(v))
            self._schedule_preview()
        slider.configure(command=on_slide)
        value_lbl.configure(text=fmt(var.get()))

    def _add_param_option(self, tid, key, label, var, values):
        row = ctk.CTkFrame(self.param_panel, fg_color="transparent")
        row.pack(fill="x", pady=5)
        ctk.CTkLabel(row, text=label, anchor="w").pack(anchor="w")

        def on_change(choice):
            var.set(choice)
            self.params[tid][key] = choice
            self._schedule_preview()
        menu = ctk.CTkOptionMenu(row, values=values, variable=var, command=on_change)
        menu.pack(fill="x")
        menu.set(var.get())

    def _add_param_check(self, tid, key, label, var):
        def on_toggle():
            self.params[tid][key] = var.get()
            self._schedule_preview()
        cb = ctk.CTkCheckBox(self.param_panel, text=label, variable=var, command=on_toggle)
        cb.pack(anchor="w", pady=5)
        if var.get():
            cb.select()

    # ==================== Pipeline ====================

    def _p(self, tid: str, key: str):
        """Liest den aktuellen Parameterwert. Bei aktivem Worker-Snapshot
        (state) ausschliesslich aus diesem — Worker-Threads duerfen keine
        Tk-Variablen lesen (Race Condition 'main thread is not in main
        loop'). Fehlt ein Key im Snapshot, wird laut fehlgeschlagen statt
        still auf Tk zuzugreifen."""
        state = getattr(self, "_active_state", None)
        if state is not None:
            row = state["params"].get(tid)
            if row is not None and key in row:
                return row[key]
            raise KeyError(f"Parameter '{tid}.{key}' fehlt im Snapshot")
        return self.param_vars[tid][key].get()

    def _snapshot_params(self) -> Dict[str, Any]:
        """Liest alle Tk-gebundenen Zustandswerte im Main-Thread in
        Plain-Dicts um. Worker-Threads erhalten diesen Snapshot explizit
        und greifen so nicht auf Tk-Variablen zu."""
        params = {}
        for tid, vars_ in getattr(self, "param_vars", {}).items():
            row = {}
            for key, var in vars_.items():
                try:
                    row[key] = var.get()
                except Exception:
                    row[key] = None
            params[tid] = row
        opacity = {}
        for tid, var in getattr(self, "opacity_vars", {}).items():
            try:
                opacity[tid] = float(var.get())
            except Exception:
                opacity[tid] = 1.0
        layers_attr = getattr(self, "layers", None)
        return {
            "params": params,
            "enabled": dict(getattr(self, "enabled", {})),
            "layers": list(PIPELINE_ORDER if layers_attr is None else layers_attr),
            "opacity": opacity,
            "mask": {
                "config": dict(getattr(self, "mask_config", None) or {}),
                "user_mask": getattr(self, "user_mask", None),
            },
        }

    def _layer_opacity(self, tid: str) -> float:
        """Deckkraft einer Ebene (Fallback 1.0 fuer headless Instanzen)."""
        vars_ = getattr(self, "opacity_vars", None)
        if vars_ and tid in vars_:
            try:
                return float(np.clip(vars_[tid].get(), 0.0, 1.0))
            except Exception:
                return 1.0
        return 1.0

    def _run_pipeline(self, img: np.ndarray,
                      state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """Wendet die sichtbaren Ebenen von unten nach oben an.

        state: optionaler Main-Thread-Snapshot aus _snapshot_params()
        fuer Worker-Threads (die keine Tk-Variablen lesen duerfen).
        """
        from core.astro_tools import AstroTools

        self._active_state = state
        try:
            out = np.asarray(img, dtype=np.float32).copy()
            if state is not None:
                enabled = state["enabled"]
                layers = state["layers"]
                opacity = state["opacity"]
            else:
                enabled = self.enabled
                layers_attr = getattr(self, "layers", None)
                layers = list(PIPELINE_ORDER if layers_attr is None else layers_attr)
                opacity = None
            for tid in layers:
                if not enabled.get(tid, False):
                    continue
                result = self._apply_tool(tid, out)
                if opacity is not None:
                    op = float(np.clip(opacity.get(tid, 1.0), 0.0, 1.0))
                else:
                    op = self._layer_opacity(tid)
                if op < 1.0:
                    base = out
                    if result.ndim == 3 and base.ndim == 2:
                        base = AstroTools.ensure_rgb(base)
                    if result.shape == base.shape:
                        out = (base * (1.0 - op) + result * op).astype(np.float32)
                    else:
                        # Form wechselnde Ebenen (z. B. Resize) nicht mischen
                        out = result
                else:
                    out = result
            return out
        finally:
            # Auch bei Exception nicht haengen bleiben (sonst liest _p
            # danach still den veralteten Snapshot)
            self._active_state = None

    def _apply_tool(self, tid: str, out: np.ndarray) -> np.ndarray:
        """Wendet ein Werkzeug an und danach bei Bedarf die selektive Maske."""
        from core.astro_tools import AstroTools
        result = self._apply_tool_raw(tid, out)
        if tid in MASKABLE_TOOLS and bool(self._tool_flag(tid, "use_mask", False)):
            mask = self._build_mask(tid, out)
            if mask is not None:
                result = AstroTools.apply_mask(
                    out, result, mask,
                    invert=bool(self._tool_flag(tid, "mask_invert", False)))
        return result

    def _apply_tool_raw(self, tid: str, out: np.ndarray) -> np.ndarray:
        """Wendet genau ein Werkzeug mit seinen aktuellen Parametern an."""
        from core.astro_tools import AstroTools
        from core import postprocessing as pp

        if tid == "gradient":
            corrected, _bg = AstroTools.remove_gradient(
                out,
                scale=int(self._p("gradient", "scale")),
                method=self._p("gradient", "method"),
                degree=int(self._p("gradient", "degree")),
            )
            mix = float(self._p("gradient", "mix"))
            out = out * (1.0 - mix) + corrected * mix

        elif tid == "denoise":
            method = self._p("denoise", "method")
            s = float(self._p("denoise", "strength"))
            if method == "nlm":
                out = AstroTools.denoise_nlm(out, strength=2.0 + 18.0 * s)
            elif method == "bilateral":
                out = AstroTools.denoise_bilateral(
                    out, diameter=5, sigma_color=0.02 + 0.15 * s, sigma_space=5.0)
            else:
                base = (0.5, 0.3, 0.2, 0.1)
                amounts = tuple(min(0.9, a * (0.4 + 1.2 * s)) for a in base)
                out = AstroTools.denoise_multiscale(out, amounts=amounts)

        elif tid == "deconvolve":
            psf = None
            if str(self._p("deconvolve", "psf_mode")).startswith("Sterne"):
                try:
                    # FWHM aus dem Sigma-Slider ableiten (FWHM = 2.355 * sigma)
                    fwhm = max(1.5, 2.355 * float(self._p("deconvolve", "psf_sigma")))
                    psf = AstroTools.estimate_psf(out, fwhm=fwhm, max_stars=30)
                except Exception:
                    psf = None  # Fallback: Gauß-PSF
            out = AstroTools.deconvolve_rl(
                out,
                psf_sigma=float(self._p("deconvolve", "psf_sigma")),
                iterations=int(self._p("deconvolve", "iterations")),
                psf=psf,
            )

        elif tid == "unsharp":
            mask = None
            if self._p("unsharp", "protect"):
                # Radius auf die aktuelle Verarbeitungsaufloesung skalieren
                # (Vorschau vs. Vollbild), damit Preview == Bake
                mask = AstroTools.star_mask(out, radius=8.0 * self._px_scale(out))
            out = AstroTools.unsharp_mask(
                out,
                radius=float(self._p("unsharp", "radius")),
                amount=float(self._p("unsharp", "amount")),
                protect_mask=mask,
            )

        elif tid == "clahe":
            t = int(self._p("clahe", "tiles"))
            out = AstroTools.clahe(
                out, clip_limit=float(self._p("clahe", "clip_limit")), tile_grid=(t, t))

        elif tid == "stars":
            mask = AstroTools.star_mask(
                out, radius=float(self._p("stars", "radius")) * self._px_scale(out))
            out = AstroTools.reduce_stars(
                out, amount=float(self._p("stars", "amount")), mask=mask)

        elif tid == "astro_filter":
            label = self._p("astro_filter", "filter")
            key = _FILTER_LABEL_TO_KEY.get(label, "ha")
            out = AstroTools.apply_astro_filter(
                out, key, strength=float(self._p("astro_filter", "strength")))

        elif tid == "channel_mixer":
            weights = [
                [float(self._p("channel_mixer", "r_r")),
                 float(self._p("channel_mixer", "r_g")),
                 float(self._p("channel_mixer", "r_b"))],
                [float(self._p("channel_mixer", "g_r")),
                 float(self._p("channel_mixer", "g_g")),
                 float(self._p("channel_mixer", "g_b"))],
                [float(self._p("channel_mixer", "b_r")),
                 float(self._p("channel_mixer", "b_g")),
                 float(self._p("channel_mixer", "b_b"))],
            ]
            out = AstroTools.channel_mixer(
                out, weights, mix=float(self._p("channel_mixer", "mix")))

        elif tid == "colorize":
            choice = self._p("colorize", "color")
            if choice == "Benutzerdefiniert":
                color = (float(self._p("colorize", "cr")),
                         float(self._p("colorize", "cg")),
                         float(self._p("colorize", "cb")))
            else:
                color = COLOR_PRESETS.get(choice, (1.0, 1.0, 1.0))
            mode = _COLORIZE_MODE_MAP.get(self._p("colorize", "mode"), "tint")
            out = AstroTools.tint_image(
                out, color,
                strength=float(self._p("colorize", "strength")),
                mode=mode)

        elif tid in ("saturation", "scnr", "neutralize"):
            if out.ndim == 3 and out.shape[2] == 3:
                if tid == "saturation":
                    out = pp.adjust_saturation(out, float(self._p("saturation", "factor")))
                elif tid == "scnr":
                    out = pp.apply_scnr(out, float(self._p("scnr", "amount")))
                else:
                    out = pp.PostProcessor.neutralize_background(
                        out, float(self._p("neutralize", "percentile")))

        elif tid == "pcc":
            if out.ndim == 3 and out.shape[2] == 3:
                from core.pcc import apply_gains
                gains = (float(self._p("pcc", "r_gain")),
                         float(self._p("pcc", "g_gain")),
                         float(self._p("pcc", "b_gain")))
                out = apply_gains(out, gains,
                                  mix=float(self._p("pcc", "mix")))

        elif tid == "hdr":
            out = AstroTools.hdr_multiscale(
                out,
                strength=float(self._p("hdr", "strength")),
                scale=float(self._p("hdr", "scale")))

        elif tid == "curves":
            points = [
                (0.0, 0.0),
                (0.25, float(self._p("curves", "shadows"))),
                (0.5, float(self._p("curves", "midtones"))),
                (0.75, float(self._p("curves", "highlights"))),
                (1.0, 1.0),
            ]
            out = AstroTools.curves(out, points)

        elif tid == "stretch_ht":
            out = AstroTools.histogram_stretch(
                out,
                black=float(self._p("stretch_ht", "black")),
                mid=float(self._p("stretch_ht", "mid")),
                white=float(self._p("stretch_ht", "white")),
            )

        elif tid == "stretch_asinh":
            out = AstroTools.arcsinh_stretch(
                out,
                black=float(self._p("stretch_asinh", "black")),
                factor=float(self._p("stretch_asinh", "factor")),
            )

        elif tid == "resize":
            out = AstroTools.resize_image(
                out,
                percent=float(self._p("resize", "percent")),
                method=str(self._p("resize", "method")))

        return out

    # ==================== Selektive Masken ====================

    def _px_scale(self, img: np.ndarray) -> float:
        """Skaliert Vollbild-px-Angaben auf die aktuelle
        Verarbeitungsaufloesung (Vorschau vs. Full-Res)."""
        working = getattr(self, "working", None)
        ref_w = working.shape[1] if working is not None else img.shape[1]
        return img.shape[1] / max(float(ref_w), 1.0)

    def _tool_flag(self, tid: str, key: str, default: Any = False) -> Any:
        """Robuster Parameter-Read (toleriert headless-Instanzen ohne Key)."""
        try:
            return self._p(tid, key)
        except Exception:
            return default

    def _mask_state(self) -> Dict[str, Any]:
        """Masken-Konfiguration + manuelle Maske. Bei aktivem Worker-
        Snapshot aus diesem (Worker duerfen keine Tk-Variablen lesen)."""
        st = getattr(self, "_active_state", None)
        if isinstance(st, dict) and "mask" in st:
            return st["mask"]
        return {
            "config": getattr(self, "mask_config", None) or {},
            "user_mask": getattr(self, "user_mask", None),
        }

    def _build_mask(self, tid: str, img: np.ndarray) -> Optional[np.ndarray]:
        """Erzeugt die selektive Maske fuer ein Werkzeug aus dessen
        Eingangsbild. px-Angaben sind auf das Vollbild bezogen und werden
        auf die aktuelle Verarbeitungsaufloesung umgerechnet."""
        import cv2
        from core.astro_tools import AstroTools
        src = str(self._tool_flag(tid, "mask_source", "Sterne") or "Sterne")
        ms = self._mask_state()
        cfg = ms.get("config") or {}
        scale = self._px_scale(img)

        if src == "Helligkeit":
            return AstroTools.brightness_mask(
                img,
                lo=float(cfg.get("bright_lo", 0.60)),
                hi=float(cfg.get("bright_hi", 0.90)))
        if src == "Manuell":
            m = ms.get("user_mask")
            if m is None:
                return None
            m = np.asarray(m, dtype=np.float32)
            if m.ndim == 3:
                m = m.mean(axis=2, dtype=np.float32)
            if m.shape != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
            soft = float(cfg.get("manual_soft", 0.0)) * scale
            if soft > 0.0:
                m = cv2.GaussianBlur(m, (0, 0), sigmaX=soft, sigmaY=soft)
            return np.clip(m, 0.0, 1.0).astype(np.float32)
        # Standard: Sterne (automatische Erkennung)
        return AstroTools.star_mask(
            img,
            radius=max(1.0, float(cfg.get("star_radius", 10.0)) * scale),
            softness=max(0.0, float(cfg.get("star_softness", 2.0)) * scale))

    def _show_help(self):
        """Oeffnet den Hilfebereich (Thema Werkzeugkasten)."""
        dlg = getattr(self, "_help_dialog", None)
        if dlg is not None:
            try:
                dlg.window.lift()
                dlg.window.focus()
                dlg._select_topic("werkzeugkasten")
                return
            except Exception:
                self._help_dialog = None
        try:
            from gui.help_dialog import HelpDialog
            self._help_dialog = HelpDialog(self.window,
                                           initial_topic="werkzeugkasten")
        except Exception as e:
            messagebox.showerror(
                "Fehler", f"Hilfe konnte nicht geoeffnet werden:\n{e}")

    def _open_mask_dialog(self):
        """Oeffnet den Dialog fuer selektive Masken (Sterne/Helligkeit/manuell)."""
        if getattr(self, "preview_source", None) is None:
            messagebox.showinfo("Kein Bild", "Bitte zuerst ein Bild laden.")
            return
        if getattr(self, "_mask_dialog", None) is not None:
            try:
                self._mask_dialog.window.lift()
                self._mask_dialog.window.focus()
                return
            except Exception:
                self._mask_dialog = None
        try:
            from gui.mask_dialog import MaskDialog
            self._mask_dialog = MaskDialog(self.window, self)
        except Exception as e:
            messagebox.showerror(
                "Fehler",
                f"Masken-Dialog konnte nicht geoeffnet werden:\n{e}")

    # ==================== Vorschau ====================

    def _schedule_preview(self):
        self._preview_dirty = True
        if self._preview_job is not None:
            try:
                self.window.after_cancel(self._preview_job)
            except Exception:
                pass
            self._preview_job = None
        if self.preview_source is not None:
            self._preview_job = self.window.after(300, self._start_preview_render)

    def _start_preview_render(self):
        self._preview_job = None
        if self.preview_source is None:
            self._preview_dirty = False
            return
        if self._busy:
            # Worker laeuft noch -> spaeter erneut versuchen (begrenzt),
            # statt den Render-Job still zu verwerfen (sonst bliebe eine
            # veraltete Vorschau stehen)
            self._preview_retries = getattr(self, "_preview_retries", 0) + 1
            if self._preview_retries <= 20:
                self._preview_job = self.window.after(250, self._start_preview_render)
            return
        self._preview_retries = 0
        self._busy = True
        src = self.preview_source
        gen = getattr(self, "_generation", 0)
        show_original = self.show_original_var.get()
        state = self._snapshot_params()  # Main-Thread-Snapshot fuer den Worker

        def work():
            try:
                result = src if show_original else self._run_pipeline(src, state)
                self._result_queue.put(("preview", result, gen))
            except Exception as e:
                self._result_queue.put(("preview_error", str(e), gen))

        threading.Thread(target=work, daemon=True).start()

    def _finish_preview(self, result, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            # Veraltetes Ergebnis (Bild zwischenzeitlich gewechselt) verwerfen
            # und bei Bedarf neu rendern
            if getattr(self, "_preview_dirty", False):
                self._schedule_preview()
            return
        self._preview_dirty = False
        self._display_array(result)
        self._draw_histogram(result)

    def _preview_error(self, msg: str, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            return
        self.status_callback(f"Vorschau-Fehler: {msg}")

    def _display_array(self, arr: np.ndarray):
        disp = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
        if disp.ndim == 3 and disp.shape[2] == 3:
            img8 = (disp * 255.0 + 0.5).astype(np.uint8)
            pil = Image.fromarray(img8, "RGB")
        else:
            if disp.ndim == 3:
                disp = disp.mean(axis=2)
            img8 = (disp * 255.0 + 0.5).astype(np.uint8)
            pil = Image.fromarray(img8, "L")

        max_w = max(self.preview_frame.winfo_width() - 24, 400)
        max_h = max(self.preview_frame.winfo_height() - 24, 300)
        w, h = pil.size
        scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
        if scale < 1.0:
            pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

        pil = self._draw_annotations(pil)

        self._preview_photo = ImageTk.PhotoImage(pil)
        self.preview_label.configure(image=self._preview_photo, text="")

    # ==================== Objekt-Annotationen ====================

    def _on_annotations_toggled(self):
        """Annotationen an/aus — benoetigt eine Plate-Solve-Loesung."""
        enabled = bool(self.annotations_var.get())
        sol = getattr(self, "wcs_solution", None)
        if enabled and getattr(sol, "wcs", None) is None:
            self.annotations_var.set(False)
            self._annotations_enabled = False
            self.status_callback(
                "Annotationen benoetigen eine Plate-Solve-Loesung "
                "(zuerst 'Plate Solving...' ausfuehren).")
            return
        self._annotations_enabled = enabled
        self._schedule_preview()

    def _draw_annotations(self, pil):
        """Zeichnet NGC/IC-Objekte als Overlay auf das Vorschau-Bild.

        Die WCS bezieht sich auf das Vollbild (self.working); die
        Positionsumrechnung skaliert auf die aktuelle Vorschau-Groesse.
        """
        if not getattr(self, "_annotations_enabled", False):
            return pil
        sol = getattr(self, "wcs_solution", None)
        wcs = getattr(sol, "wcs", None) if sol is not None else None
        working = getattr(self, "working", None)
        if wcs is None or working is None:
            return pil
        try:
            from core.dso_catalog import DsoCatalog
            from PIL import ImageDraw, ImageFont

            w_full = float(working.shape[1])
            h_full = float(working.shape[0])
            fx = pil.size[0] / max(w_full, 1.0)
            fy = pil.size[1] / max(h_full, 1.0)

            center = wcs.pixel_to_world(w_full / 2.0, h_full / 2.0)
            corner = wcs.pixel_to_world(0.0, 0.0)
            radius = float(center.separation(corner).deg) * 1.05 + 0.01

            cat = DsoCatalog.load_default()
            objs = cat.cone_query(float(center.ra.deg),
                                  float(center.dec.deg), radius)
            if len(objs["ra"]) == 0:
                return pil

            px, py = wcs.world_to_pixel_values(objs["ra"], objs["dec"])
            draw = ImageDraw.Draw(pil, "RGBA")
            try:
                font = ImageFont.truetype("arial.ttf", 13)
            except Exception:
                font = ImageFont.load_default()

            W, H = pil.size
            for k in range(len(objs["ra"])):
                mag = float(objs["mag"][k])
                if np.isfinite(mag) and mag > 14.0:
                    continue  # zu lichtschwach fuer typische Amateurbilder
                x = float(px[k]) * fx
                y = float(py[k]) * fy
                if not (0 <= x < W and 0 <= y < H):
                    continue
                r = 5
                draw.ellipse([x - r, y - r, x + r, y + r],
                             outline=(80, 200, 255, 220), width=2)
                label = str(objs["label"][k])
                if label:
                    draw.text((x + r + 3, y - 7), label,
                              fill=(120, 220, 255, 255), font=font,
                              stroke_width=2, stroke_fill=(0, 0, 0, 200))
            return pil
        except Exception as e:
            self.status_callback(f"Annotationen fehlgeschlagen: {e}")
            return pil

    def _draw_histogram(self, arr: np.ndarray):
        canvas = self.hist_canvas
        canvas.delete("all")
        w = max(canvas.winfo_width(), 200)
        h = max(canvas.winfo_height(), 60)
        try:
            from core.astro_tools import AstroTools
            counts, _edges = AstroTools.histogram(np.clip(arr, 0.0, 1.0), bins=128)
        except Exception:
            return
        counts = np.asarray(counts, dtype=np.float64)
        if counts.size == 0 or counts.max() <= 0:
            return
        logc = np.log1p(counts)
        logc /= logc.max()
        n = len(logc)
        pts = []
        for i, v in enumerate(logc):
            x = 5 + i / max(n - 1, 1) * (w - 10)
            y = h - 5 - v * (h - 15)
            pts.extend([x, y])
        if len(pts) >= 4:
            canvas.create_line(*pts, fill="#4a9eff", width=2)

    # ==================== Bild laden / setzen ====================

    @staticmethod
    def _downscale(arr: np.ndarray) -> np.ndarray:
        import cv2
        h, w = arr.shape[:2]
        m = max(h, w)
        if m <= PREVIEW_MAX_SIZE:
            return arr.copy()
        f = PREVIEW_MAX_SIZE / m
        return cv2.resize(arr, (max(1, int(w * f)), max(1, int(h * f))),
                          interpolation=cv2.INTER_AREA)

    def _set_image(self, arr: np.ndarray, source_name: str):
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        elif arr.ndim == 3 and arr.shape[2] not in (1, 3):
            arr = arr.mean(axis=2)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]

        mx = float(arr.max()) if arr.size else 0.0
        if mx > 1.5:
            hi = float(np.percentile(arr, 99.9))
            if hi > 1e-12:
                arr = arr * (1.0 / hi)
                self.status_callback(f"Bild auf 0..1 skaliert (Maximum war {mx:.1f})")
            else:
                # p99.9 ~ 0 (z. B. fast nur Nullpixel mit einzelnen
                # Ausreissern): Skalierung wuerde eskalieren -> clippe
                arr = np.clip(arr, 0.0, 1.0)
                self.status_callback(
                    f"Bild nicht skalierbar (p99.9~0, Maximum {mx:.1f}) — auf 0..1 geclippt")

        self.original = arr.copy()
        self.working = arr
        self.preview_source = self._downscale(arr)
        # Neue Bildgeometrie -> WCS-Loesung und manuelle Maske ungueltig
        self.wcs_solution = None
        self.user_mask = None
        # Generation erhoehen: Ergebnisse aelterer Worker werden verworfen
        self._generation = getattr(self, "_generation", 0) + 1

        h, w = arr.shape[:2]
        channels = arr.shape[2] if arr.ndim == 3 else 1
        self.info_var.set(f"{source_name}: {w}x{h} px, {channels} Kanal/Kanäle")
        self.star_info_var.set("")
        self._schedule_preview()

    def _load_image_dialog(self):
        if getattr(self, "_busy", False):
            self.status_callback("Bitte warten — eine Bearbeitung läuft noch.")
            return
        path = filedialog.askopenfilename(
            title="Bild laden",
            filetypes=[
                ("Alle unterstützten", "*.fits *.fit *.fts *.tiff *.tif *.png *.jpg *.jpeg *.bmp"),
                ("FITS", "*.fits *.fit *.fts"),
                ("TIFF", "*.tiff *.tif"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("Alle Dateien", "*.*"),
            ])
        if not path:
            return
        try:
            from core.image_loader import ImageLoader
            data, _meta = ImageLoader.load_image(path, preserve_color=True)
            self.current_file_path = path
            self._set_image(data, Path(path).name)
        except Exception as e:
            messagebox.showerror("Fehler", f"Bild konnte nicht geladen werden:\n{e}")

    def _load_result(self):
        if getattr(self, "_busy", False):
            self.status_callback("Bitte warten — eine Bearbeitung läuft noch.")
            return
        if self.result_getter is None:
            messagebox.showinfo("Keine Quelle", "Keine Ergebnis-Quelle verbunden.")
            return
        result = self.result_getter()
        if result is None:
            messagebox.showinfo("Kein Ergebnis",
                                "Noch kein Stacking-Ergebnis vorhanden.\n\nFühren Sie zuerst ein Stacking durch.")
            return
        self._set_image(np.asarray(result, dtype=np.float32), "Stacking-Ergebnis")

    def _open_pcc(self):
        """Oeffnet den PCC-Dialog (photometrische Farbkalibrierung)."""
        if getattr(self, "_pcc_dialog", None) is not None:
            try:
                self._pcc_dialog.window.lift()
                self._pcc_dialog.window.focus()
                return
            except Exception:
                self._pcc_dialog = None
        try:
            from gui.pcc_dialog import PccDialog
            self._pcc_dialog = PccDialog(self.window, self)
        except Exception as e:
            messagebox.showerror(
                "Fehler",
                f"PCC-Dialog konnte nicht geoeffnet werden:\n{e}")

    def _open_fits_header(self):
        """Oeffnet den FITS-Header-Browser (mit aktueller Datei vorbelegt)."""
        if getattr(self, "_fits_dialog", None) is not None:
            try:
                self._fits_dialog.window.lift()
                self._fits_dialog.window.focus()
                return
            except Exception:
                self._fits_dialog = None
        try:
            from gui.fits_header_dialog import FitsHeaderDialog
            initial = self.current_file_path or None
            if initial and not initial.lower().endswith((".fits", ".fit", ".fts")):
                initial = None
            self._fits_dialog = FitsHeaderDialog(self.window, initial)
        except Exception as e:
            messagebox.showerror(
                "Fehler",
                f"FITS-Header-Browser konnte nicht geoeffnet werden:\n{e}")

    def _open_platesolve(self):
        """Oeffnet den Plate-Solve-Dialog (Astrometrie mit WCS via Gaia)."""
        if getattr(self, "_ps_dialog", None) is not None:
            try:
                self._ps_dialog.window.lift()
                self._ps_dialog.window.focus()
                return
            except Exception:
                self._ps_dialog = None
        try:
            from gui.platesolve_dialog import PlateSolveDialog
            self._ps_dialog = PlateSolveDialog(self.window, self)
        except Exception as e:
            messagebox.showerror(
                "Fehler",
                f"Plate-Solve-Dialog konnte nicht geoeffnet werden:\n{e}")

    # ==================== Automatikmodus ====================

    def _set_tool_params(self, tid: str, params: Dict[str, Any]):
        """Setzt Parameterwerte (Tk-Variablen + params-Dict, falls vorhanden)."""
        vars_ = getattr(self, "param_vars", {}).get(tid, {})
        params_dict = getattr(self, "params", {}).get(tid, {})
        for key, value in params.items():
            var = vars_.get(key)
            if var is not None:
                try:
                    var.set(value)
                except Exception:
                    pass
            if key in params_dict:
                params_dict[key] = value

    def _enable_tool(self, tid: str):
        self.enabled[tid] = True
        var = getattr(self, "_enable_vars", {}).get(tid)
        if var is not None:
            try:
                var.set(True)
            except Exception:
                pass

    def _auto_process(self):
        """
        Automatikmodus: analysiert das aktuelle Bild (im Worker-Thread,
        damit die UI bei großen Bildern nicht einfriert) und konfiguriert
        eine sinnvolle Ebenen-Kette mit aus den Bildstatistiken abgeleiteten
        Parametern. Die aktivierten Ebenen bleiben danach manuell anpassbar.
        """
        img = getattr(self, "working", None)
        if img is None:
            try:
                messagebox.showinfo("Kein Bild", "Bitte zuerst ein Bild laden.")
            except Exception:
                pass
            return
        if getattr(self, "_busy", False):
            # Bearbeitung laeuft noch (z. B. Vorschau-Render) -> kurz warten
            # und erneut versuchen, statt den Klick still zu verwerfen
            self._auto_retries = getattr(self, "_auto_retries", 0) + 1
            if self._auto_retries <= 20 and hasattr(self, "window"):
                self.window.after(300, self._auto_process)
            return
        self._auto_retries = 0

        # Headless (ohne Fenster/Queue): synchron rechnen
        if not hasattr(self, "window"):
            from core.astro_tools import AstroTools
            self._apply_auto_config(AstroTools.analyze_image(img))
            return

        self._busy = True
        self.status_callback("Automatik: analysiere Bild...")
        src = img
        gen = getattr(self, "_generation", 0)

        def work():
            try:
                from core.astro_tools import AstroTools
                a = AstroTools.analyze_image(src)
                self._result_queue.put(("auto", a, gen))
            except Exception as e:
                self._result_queue.put(("auto_error", str(e), gen))

        threading.Thread(target=work, daemon=True).start()

    def _finish_auto(self, a: Dict[str, Any], gen=None):
        """Uebernimmt die Worker-Analyse in die Konfiguration (Main-Thread)."""
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            return  # Bild zwischenzeitlich gewechselt -> Analyse verwerfen
        self._apply_auto_config(a)

    def _auto_error(self, msg: str, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            return
        self.status_callback(f"Automatik fehlgeschlagen: {msg}")

    def _apply_auto_config(self, a: Dict[str, Any]):
        """Setzt die Ebenen-Kette anhand der Bildanalyse (Main-Thread)."""
        # Sichtbarkeit zuruecksetzen (Parameterwerte bleiben erhalten)
        for tid in list(getattr(self, "enabled", {}).keys()):
            self.enabled[tid] = False
        for var in getattr(self, "_enable_vars", {}).values():
            try:
                var.set(False)
            except Exception:
                pass

        applied = []

        # 1. Gradienten-Korrektur (nur bei erkanntem Hintergrundverlauf)
        if a["gradient"]:
            self._set_tool_params("gradient", {
                "method": "polynomial",
                "degree": 3,
                "scale": int(max(20, min(a["width"], a["height"]) // 4)),
                "mix": 1.0,
            })
            self._enable_tool("gradient")
            applied.append("Gradient")

        # 2. Rauschreduktion (bei relevantem Rauschen)
        noise_rel = a["noise"] / max(a["p999"], 1e-6)
        if noise_rel > 0.01:
            s = float(np.clip(noise_rel * 8.0, 0.15, 0.7))
            self._set_tool_params("denoise", {"method": "nlm", "strength": s})
            self._enable_tool("denoise")
            applied.append(f"Denoise ({s:.0%})")

        # 3. HDR-Dynamikkompression (bei hohem Dynamikumfang)
        if a["dynamic_range"] > 40.0:
            s = float(np.clip(math.log10(max(a["dynamic_range"], 10.0)) / 4.0,
                             0.2, 0.8))
            self._set_tool_params("hdr", {
                "strength": s,
                "scale": int(max(16, min(a["width"], a["height"]) // 8)),
            })
            self._enable_tool("hdr")
            applied.append(f"HDR ({s:.0%})")

        # 4. Hintergrund neutralisieren (nur RGB)
        if a["is_rgb"]:
            self._set_tool_params("neutralize", {"percentile": 30})
            self._enable_tool("neutralize")
            applied.append("Neutralisieren")

        # 5. Stretch (immer): Schwarzpunkt unter dem Himmel (p35-Schaetzung,
        #    robust gegen grossflaechigen Nebel), Weißpunkt am 99.9%-Perzentil,
        #    Mittelton hebt den Himmel leicht an
        sky = a.get("sky", a["background"])
        black = float(np.clip(sky - 2.5 * a["noise"], 0.0, 0.5))
        white = float(np.clip(a["p999"] * 1.02, 0.5, 1.0))
        mid = float(np.clip(sky + 4.0 * a["noise"],
                             black + 0.02, white - 0.02))
        self._set_tool_params("stretch_ht",
                              {"black": black, "mid": mid, "white": white})
        self._enable_tool("stretch_ht")
        applied.append("Stretch")

        # UI aktualisieren
        if hasattr(self, "tool_list"):
            self._rebuild_layer_list()
            if getattr(self, "selected_tool", None):
                self._build_param_panel(self.selected_tool)
        if hasattr(self, "window"):
            self._schedule_preview()

        msg = (f"Automatik: {a['n_stars']} Sterne (FWHM {a['fwhm']:.1f} px), "
               f"Hintergrund {a['background']:.3f}, Rauschen {a['noise']:.4f} | "
               f"Aktiviert: {', '.join(applied)}")
        cb = getattr(self, "status_callback", None)
        if cb:
            cb(msg)

    # ==================== Übernehmen / Zurücksetzen / Speichern ====================

    def _reset_tools(self):
        for tid, var in self._enable_vars.items():
            var.set(False)
            self.enabled[tid] = False
        for var in getattr(self, "opacity_vars", {}).values():
            var.set(1.0)
        if hasattr(self, "layers"):
            self.layers = list(PIPELINE_ORDER)
        self.selected_tool = None
        if hasattr(self, "tool_list"):
            self._rebuild_layer_list()
            self.param_title_var.set("Werkzeug wählen")
            for w in self.param_panel.winfo_children():
                w.destroy()

    def _reset(self):
        if getattr(self, "_busy", False):
            self.status_callback("Bitte warten — eine Bearbeitung läuft noch.")
            return
        if self.original is None:
            return
        self.working = self.original.copy()
        self.preview_source = self._downscale(self.working)
        # Generation erhoehen: Ergebnisse aelterer Worker werden verworfen
        self._generation = getattr(self, "_generation", 0) + 1
        self._reset_tools()
        self.status_callback("Auf Original zurückgesetzt.")
        self._schedule_preview()

    def _apply_bake(self):
        if self.working is None or self._busy:
            return
        self._busy = True
        self.status_callback("Wende Werkzeugkette in voller Auflösung an...")
        src = self.working
        gen = getattr(self, "_generation", 0)
        state = self._snapshot_params()

        def work():
            try:
                result = self._run_pipeline(src, state)
                self._result_queue.put(("bake", result, gen))
            except Exception as e:
                self._result_queue.put(("bake_error", str(e), gen))

        threading.Thread(target=work, daemon=True).start()

    def _finish_bake(self, result, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            self.status_callback(
                "Übernehmen verworfen — das Bild wurde zwischenzeitlich gewechselt.")
            return
        result = np.asarray(result, dtype=np.float32)
        if self.working is not None and result.shape != self.working.shape:
            # Geometrie geaendert (z. B. Resize) -> WCS/Manualmaske ungueltig
            self.wcs_solution = None
            self.user_mask = None
        self.working = result
        self.preview_source = self._downscale(self.working)
        self._generation = getattr(self, "_generation", 0) + 1
        self._reset_tools()
        if hasattr(self, "info_var"):
            h, w = self.working.shape[:2]
            ch = self.working.shape[2] if self.working.ndim == 3 else 1
            self.info_var.set(f"Übernommen: {w}x{h} px, {ch} Kanal/Kanäle")
        self.status_callback("Werkzeugkette übernommen — neue Bearbeitungsbasis.")
        self._schedule_preview()

    def _bake_error(self, msg: str, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            return
        self.status_callback(f"Fehler beim Übernehmen: {msg}")
        messagebox.showerror("Fehler", f"Werkzeugkette fehlgeschlagen:\n{msg}")

    def _save_dialog(self):
        if self.working is None:
            messagebox.showinfo("Kein Bild", "Bitte zuerst ein Bild laden.")
            return
        if self._busy:
            return
        # Busy VOR dem modalen Dateidialog setzen — dessen Event-Loop
        # koennte sonst einen konkurrierenden Preview-Worker starten
        self._busy = True
        path = filedialog.asksaveasfilename(
            title="Bild speichern als",
            defaultextension=".tiff",
            filetypes=[("TIFF", "*.tiff"), ("PNG", "*.png"), ("FITS", "*.fits")])
        if not path:
            self._busy = False
            return
        self.status_callback("Speichere in voller Auflösung...")
        src = self.working
        gen = getattr(self, "_generation", 0)
        state = self._snapshot_params()

        def work():
            try:
                result = self._run_pipeline(src, state)
                # Geometrie geaendert (z. B. Resize)? -> WCS waere falsch
                geometry_changed = result.shape != src.shape
                ok = self._save_array(result, path,
                                      allow_wcs=not geometry_changed)
                note = ""
                if ok:
                    if getattr(self, "_last_save_wcs_written", False):
                        note = " (mit WCS)"
                    elif geometry_changed and str(path).lower().endswith(".fits"):
                        note = " (ohne WCS — Bildgeometrie wurde geändert)"
                self._result_queue.put(("save", ok, path, gen, note))
            except Exception as e:
                self._result_queue.put(("save_error", str(e), gen))

        threading.Thread(target=work, daemon=True).start()

    def _finish_save(self, ok: bool, path: str, gen=None, note: str = ""):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            self.status_callback(
                "Speichern verworfen — das Bild wurde zwischenzeitlich gewechselt.")
            return
        if ok:
            if not note:
                note = (" (mit WCS)"
                        if getattr(self, "_last_save_wcs_written", False) else "")
            self.status_callback(f"Gespeichert: {path}{note}")
            messagebox.showinfo("Gespeichert", f"Bild gespeichert:\n{path}{note}")
        else:
            messagebox.showerror("Fehler", "Bild konnte nicht gespeichert werden.")

    def _save_error(self, msg: str, gen=None):
        self._busy = False
        if gen is not None and gen != getattr(self, "_generation", 0):
            return
        messagebox.showerror("Fehler", f"Speichern fehlgeschlagen:\n{msg}")

    def _save_array(self, arr: np.ndarray, path: str,
                    allow_wcs: bool = True) -> bool:
        import cv2
        from core.image_loader import ImageLoader

        ext = Path(path).suffix.lower()
        data = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
        self._last_save_wcs_written = False

        # WCS-Header mitschreiben, wenn eine Loesung vorliegt (nur FITS)
        # und die Bildgeometrie unveraendert ist (allow_wcs=False bei
        # z. B. aktivem Resize — sonst waere die Astrometrie falsch)
        wcs_header = None
        sol = getattr(self, "wcs_solution", None)
        if allow_wcs and ext == ".fits" and sol is not None \
                and getattr(sol, "success", False) \
                and getattr(sol, "wcs", None) is not None:
            try:
                # relax=True: SIP-Verzeichnungskoeffizienten (A_/B_-Keys)
                # mit in den Header aufnehmen
                wcs_header = sol.wcs.to_header(relax=True)
            except Exception:
                wcs_header = None

        if data.ndim == 3 and data.shape[2] == 3:
            bgr = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
            if ext in (".tiff", ".tif"):
                return bool(cv2.imwrite(path, (bgr * 65535.0 + 0.5).astype(np.uint16)))
            elif ext == ".fits":
                from astropy.io import fits
                hdu = fits.PrimaryHDU(
                    (data.transpose(2, 0, 1) * 65535.0 + 0.5).astype(np.uint16))
                if wcs_header is not None:
                    hdu.header.extend(wcs_header, update=True)
                    self._last_save_wcs_written = True
                hdu.writeto(path, overwrite=True)
                return True
            else:
                return bool(cv2.imwrite(path, (bgr * 255.0 + 0.5).astype(np.uint8)))
        else:
            if data.ndim == 3:
                data = data.mean(axis=2)
            fmt = "fits" if ext == ".fits" else ("png" if ext == ".png" else "tiff")
            if fmt == "fits" and wcs_header is not None:
                ok = ImageLoader.save_image(data, path, format="fits",
                                            header=wcs_header)
                self._last_save_wcs_written = bool(ok)
                return bool(ok)
            return ImageLoader.save_image(data, path, format=fmt)

    # ==================== Stern-Analyse ====================

    def _analyze_stars(self):
        if self.preview_source is None:
            messagebox.showinfo("Kein Bild", "Bitte zuerst ein Bild laden.")
            return
        self.star_info_var.set("Analysiere Sterne...")
        src = self.preview_source
        working_w = self.working.shape[1] if self.working is not None else src.shape[1]

        def work():
            try:
                from core.astro_tools import AstroTools
                gray = src.mean(axis=2) if src.ndim == 3 else src
                stars = AstroTools.detect_stars(gray)
                n = len(stars["x"])
                if n > 0:
                    fwhm = AstroTools.measure_fwhm(gray, stars)
                    scale = src.shape[1] / max(working_w, 1)
                    fwhm_full = fwhm / max(scale, 1e-6)
                    msg = f"{n} Sterne gefunden\nMedian FWHM: {fwhm_full:.2f} px (Vollbild)"
                else:
                    msg = "Keine Sterne gefunden"
                self._result_queue.put(("stars", msg))
            except Exception as e:
                self._result_queue.put(("stars", f"Fehler: {e}"))

        threading.Thread(target=work, daemon=True).start()
