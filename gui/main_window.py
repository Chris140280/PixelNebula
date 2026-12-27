"""
Main Window GUI (CustomTkinter)
Hauptfenster der PixelNebula Anwendung — modernes Dark-Theme

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import json
from pathlib import Path
from typing import List, Optional, Callable, Set
import queue
import os
import time

import customtkinter as ctk
from PIL import Image, ImageTk

from core.processor import StackingProcessor
from core.project import Project, ProjectSettings, ProjectManager
from core.batch import BatchQueue, BatchJob, JobStatus
from core.raw_loader import RawLoader, RAWPY_AVAILABLE
from core.master_library import MasterLibrary
from core.applog import user_data_dir, get_logger


# ==================== Style-Helfer ====================

LISTBOX_BG = "#242424"
LISTBOX_FG = "#e8e8e8"
ACCENT = "#1f6aa5"


def make_dark_listbox(parent, height: int = 10) -> tk.Listbox:
    """Dunkel gestylte Listbox für CTk-Layouts"""
    lb = tk.Listbox(
        parent, height=height,
        bg=LISTBOX_BG, fg=LISTBOX_FG,
        selectbackground=ACCENT, selectforeground="white",
        highlightthickness=0, borderwidth=0, relief="flat",
        activestyle="none", font=("Segoe UI", 10),
    )
    return lb


def make_dark_scrollbar(parent, command) -> tk.Scrollbar:
    return tk.Scrollbar(
        parent, orient=tk.VERTICAL, command=command,
        bg="#2b2b2b", troughcolor="#1a1a1a",
        activebackground="#3d3d3d", borderwidth=0, highlightthickness=0,
    )


def setup_dark_treeview_style():
    """Dunkles Theme für ttk.Treeview"""
    style = ttk.Style()
    style.configure("Dark.Treeview", background=LISTBOX_BG, fieldbackground=LISTBOX_BG,
                    foreground=LISTBOX_FG, rowheight=26, borderwidth=0)
    style.configure("Dark.Treeview.Heading", background="#1f1f1f", foreground=LISTBOX_FG,
                    relief="flat", font=("Segoe UI", 10, "bold"))
    style.map("Dark.Treeview",
              background=[("selected", ACCENT)],
              foreground=[("selected", "white")])


class MainWindow:
    """Hauptfenster der Anwendung (CustomTkinter)"""

    PAGES = [
        ("light", "Light Frames"),
        ("calibration", "Kalibrierung"),
        ("settings", "Einstellungen"),
        ("post", "Nachbearbeitung"),
        ("advanced", "Erweitert"),
        ("batch", "Batch"),
    ]

    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("PixelNebula - Astrofotografie Stacking & Bildbearbeitung")
        self.root.geometry("1280x860")
        self.root.minsize(1100, 700)

        self._set_icon()

        # Processor und Batch Queue
        self.processor = StackingProcessor()
        self.processor.set_status_callback(self._on_status_update)
        self.processor.set_progress_callback(self._on_progress_update)

        self.batch_queue = BatchQueue()
        self.batch_queue.processor_factory = lambda: StackingProcessor()
        self.batch_queue.on_job_completed = self._on_batch_job_completed
        self.batch_queue.on_queue_completed = self._on_batch_queue_completed

        # Aktuelles Projekt
        self.current_project = Project(name="Neues Projekt")

        # Thread-sichere Queue für UI Updates
        self.ui_queue = queue.Queue()
        self.processing = False

        # Aktiver Processor (für Abbruch)
        self.active_processor: Optional[StackingProcessor] = None
        self.last_processor: Optional[StackingProcessor] = None

        # ETA-Berechnung
        self._eta_start_time: float = 0.0
        self._eta_last_current: int = 0
        self._eta_last_total: int = 0

        # Master-Bibliothek
        self.master_library = MasterLibrary()

        # Dateilisten
        self.light_files: List[str] = []
        self.bias_files: List[str] = []
        self.dark_files: List[str] = []
        self.flat_files: List[str] = []

        # Manuell ausgeschlossene Light Frames (Blink-Comparator)
        self.excluded_lights: Set[str] = set()

        # Logging & Autosave
        self._log = get_logger("gui")
        self._autosave_path = user_data_dir() / "autosave.pnb"
        self._last_autosave_json = ""

        # Seiten-Referenzen
        self._pages = {}
        self._sidebar_buttons = {}
        self._active_page = None

        self._setup_ui()
        self._poll_queue()
        self._detect_gpu_async()
        self._show_page("light")

        # Crash-Recovery: Autosave-Timer + Wiederherstellungs-Angebot
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(1000, self._offer_autosave_restore)
        self.root.after(30000, self._autosave_tick)

    # ==================== Setup ====================

    def _detect_gpu_async(self):
        """Erkennt die OpenCL-GPU im Hintergrund und aktualisiert die Anzeige"""
        def detect():
            try:
                from core.gpu import GPUAccelerator
                gpu = GPUAccelerator()
                info = gpu.get_info()
                self.ui_queue.put(('gpu_info', info, None, None))
            except Exception as e:
                self.ui_queue.put(('gpu_info', f"Fehler: {e}", None, None))

        threading.Thread(target=detect, daemon=True).start()

    def _set_icon(self):
        """Setzt das Anwendungsicon"""
        icon_paths = [
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "PixelNebula.ico"),
            "assets/PixelNebula.ico",
            "PixelNebula.ico",
        ]
        for icon_path in icon_paths:
            try:
                if os.path.exists(icon_path):
                    self.root.iconbitmap(icon_path)
                    return
            except Exception:
                continue

    def _setup_ui(self):
        """Erstellt die Benutzeroberfläche"""
        setup_dark_treeview_style()

        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        # === Top-Toolbar ===
        toolbar = ctk.CTkFrame(self.root, height=52, corner_radius=0)
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.grid_propagate(False)

        ctk.CTkLabel(toolbar, text="PixelNebula",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(side="left", padx=(16, 4))
        ctk.CTkLabel(toolbar, text="Astro-Stacking & Bildbearbeitung",
                     text_color="gray").pack(side="left", padx=(0, 20))

        ctk.CTkButton(toolbar, text="Neu", width=70, command=self._new_project).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Öffnen", width=80, command=self._open_project).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Speichern", width=90, command=self._save_project).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Speichern als", width=110, command=self._save_project_as).pack(side="left", padx=3)

        ctk.CTkLabel(toolbar, text="").pack(side="left", padx=8)

        ctk.CTkButton(toolbar, text="Stacking starten", width=140,
                      command=self._start_processing,
                      fg_color="#1f6aa5", hover_color="#2a7ab5").pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Qualität analysieren", width=150,
                      command=self._analyze_quality).pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Bildbearbeitung", width=130,
                      command=self._open_toolbox,
                      fg_color="#6b3fa0", hover_color="#7d4fb5").pack(side="left", padx=3)
        ctk.CTkButton(toolbar, text="Hilfe", width=60, command=self._show_help).pack(side="right", padx=12)
        ctk.CTkButton(toolbar, text="Über", width=60, command=self._show_about).pack(side="right", padx=12)

        # === Body: Sidebar + Content ===
        body = ctk.CTkFrame(self.root, corner_radius=0, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew")
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # Sidebar
        sidebar = ctk.CTkFrame(body, width=190, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(sidebar, text="Navigation",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color="gray").pack(pady=(18, 10))

        for key, label in self.PAGES:
            btn = ctk.CTkButton(
                sidebar, text=label, anchor="w", height=38,
                fg_color="transparent", hover_color="#3a3a3a",
                text_color="#e8e8e8",
                command=lambda k=key: self._show_page(k),
            )
            btn.pack(fill="x", padx=10, pady=3)
            self._sidebar_buttons[key] = btn

        # Content
        self.content = ctk.CTkFrame(body, corner_radius=0, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=(14, 14), pady=(14, 0))
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self._pages["light"] = self._build_page_light(self.content)
        self._pages["calibration"] = self._build_page_calibration(self.content)
        self._pages["settings"] = self._build_page_settings(self.content)
        self._pages["post"] = self._build_page_post(self.content)
        self._pages["advanced"] = self._build_page_advanced(self.content)
        self._pages["batch"] = self._build_page_batch(self.content)

        for page in self._pages.values():
            page.grid(row=0, column=0, sticky="nsew")
            page.grid_remove()

        # === Statusleiste ===
        statusbar = ctk.CTkFrame(self.root, height=64, corner_radius=0)
        statusbar.grid(row=2, column=0, sticky="ew")
        statusbar.grid_propagate(False)
        statusbar.grid_columnconfigure(0, weight=1)

        self.progress_bar = ctk.CTkProgressBar(statusbar, height=8)
        self.progress_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(10, 2))
        self.progress_bar.set(0)

        self.status_var = tk.StringVar(value="Bereit")
        ctk.CTkLabel(statusbar, textvariable=self.status_var, anchor="w").grid(
            row=1, column=0, sticky="w", padx=16, pady=(0, 8))

        self.cancel_button = ctk.CTkButton(statusbar, text="Abbrechen", width=110,
                                           command=self._cancel_processing,
                                           state="disabled",
                                           fg_color="#8a3b3b", hover_color="#a04a4a")
        self.cancel_button.grid(row=1, column=1, sticky="e", padx=16, pady=(0, 8))

    def _show_page(self, key: str):
        """Zeigt die ausgewählte Seite und hebt den Sidebar-Button hervor"""
        if self._active_page == key:
            return
        for k, page in self._pages.items():
            if k == key:
                page.grid()
            else:
                page.grid_remove()
        for k, btn in self._sidebar_buttons.items():
            if k == key:
                btn.configure(fg_color=ACCENT, hover_color=ACCENT)
            else:
                btn.configure(fg_color="transparent", hover_color="#3a3a3a")
        self._active_page = key

    # ==================== Widget-Helfer ====================

    def _card(self, parent, title: str) -> ctk.CTkFrame:
        """Erstellt eine Karte (Section) mit Titel"""
        card = ctk.CTkFrame(parent, corner_radius=10, border_width=1,
                            border_color="#3a3a3a")
        card.pack(fill="x", pady=(0, 12), padx=2)
        ctk.CTkLabel(card, text=title,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(10, 4))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=14, pady=(0, 12))
        card.inner = inner
        return card

    def _check(self, parent, text: str, var: tk.BooleanVar) -> ctk.CTkCheckBox:
        """Checkbox mit zwei-Wege-Sync zur Variable"""
        cb = ctk.CTkCheckBox(parent, text=text, variable=var)
        cb.pack(anchor="w", pady=3)

        def on_var(*_):
            if var.get():
                cb.select()
            else:
                cb.deselect()
        var.trace_add("write", on_var)
        return cb

    def _option_row(self, parent, label: str, var: tk.StringVar, values: List[str], width: int = 170):
        """Label + OptionMenu mit Sync"""
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        ctk.CTkLabel(row, text=label, width=210, anchor="w").pack(side="left")
        menu = ctk.CTkOptionMenu(row, values=values, variable=var, width=width)
        menu.pack(side="right")
        menu.set(var.get())

        def on_var(*_):
            menu.set(var.get())
        var.trace_add("write", on_var)
        return menu

    @staticmethod
    def _fmt_val(v: float, is_int: bool, fmt: Optional[str]) -> str:
        if is_int:
            return str(int(round(v)))
        return (fmt or "{:.2f}").format(v)

    def _slider_row(self, parent, label: str, var, from_: float, to: float,
                    is_int: bool = False, fmt: Optional[str] = None):
        """Label + Wertanzeige + Slider mit zwei-Wege-Sync"""
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        ctk.CTkLabel(row, text=label, width=210, anchor="w").pack(side="left")
        value_lbl = ctk.CTkLabel(row, text="", width=64, anchor="e")
        value_lbl.pack(side="right", padx=(8, 0))
        slider = ctk.CTkSlider(row, from_=from_, to=to, width=240)
        slider.pack(side="right")
        slider.set(var.get())
        value_lbl.configure(text=self._fmt_val(var.get(), is_int, fmt))

        def on_slide(v):
            var.set(int(round(v)) if is_int else float(v))
            value_lbl.configure(text=self._fmt_val(v, is_int, fmt))
        slider.configure(command=on_slide)

        def on_var(*_):
            v = var.get()
            slider.set(v)
            value_lbl.configure(text=self._fmt_val(v, is_int, fmt))
        var.trace_add("write", on_var)
        return slider

    def _entry_row(self, parent, label: str, var, width: int = 130):
        """Label + Entry (für große Wertebereiche)"""
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        ctk.CTkLabel(row, text=label, width=210, anchor="w").pack(side="left")
        entry = ctk.CTkEntry(row, textvariable=var, width=width)
        entry.pack(side="right")
        return entry

    def _button_row(self, parent, buttons: List[tuple]):
        """Reihe von Buttons: buttons = [(text, command), ...]"""
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(6, 0))
        for text, cmd in buttons:
            ctk.CTkButton(row, text=text, width=110, height=30,
                          command=cmd).pack(side="left", padx=(0, 6))
        return row

    def _file_list_card(self, parent, title: str, frame_type: str, height: int,
                        compact: bool = False) -> tk.Listbox:
        """Karte mit Dateiliste + Buttons; gibt die Listbox zurück"""
        card = self._card(parent, title)
        inner = card.inner

        list_frame = ctk.CTkFrame(inner, fg_color="transparent")
        list_frame.pack(fill="both", expand=True)

        lb = make_dark_listbox(list_frame, height=height)
        lb.pack(side="left", fill="both", expand=True)
        sb = make_dark_scrollbar(list_frame, command=lb.yview)
        sb.pack(side="right", fill="y")
        lb.configure(yscrollcommand=sb.set)

        if compact:
            self._button_row(inner, [
                ("+", lambda: self._add_files(frame_type)),
                ("-", lambda: self._remove_selected(frame_type)),
                ("Leeren", lambda: self._clear_files(frame_type)),
            ])
        else:
            self._button_row(inner, [
                ("Hinzufügen", lambda: self._add_files(frame_type)),
                ("Ordner", lambda: self._add_folder(frame_type)),
                ("Entfernen", lambda: self._remove_selected(frame_type)),
                ("Leeren", lambda: self._clear_files(frame_type)),
            ])
        return lb

    # ==================== Seiten ====================

    def _build_page_light(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color="transparent")

        self.light_listbox = self._file_list_card(
            page, "Light Frames (Himmelsobjekte)", 'light', height=16)

        blink_row = ctk.CTkFrame(page, fg_color="transparent")
        blink_row.pack(fill="x", padx=4, pady=(0, 4))
        ctk.CTkButton(blink_row, text="Blink-Comparator...", width=170,
                      command=self._open_blink).pack(side="left")
        ctk.CTkLabel(blink_row, text="Frames visuell sichten und schlechte ausschließen",
                     text_color="gray").pack(side="left", padx=10)

        self.light_info_var = tk.StringVar(value="0 Bilder")
        ctk.CTkLabel(page, textvariable=self.light_info_var,
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=4, pady=(0, 6))

        if RAWPY_AVAILABLE:
            raw_ext = ", ".join(sorted(list(RawLoader.get_raw_extensions())[:8])) + "..."
            ctk.CTkLabel(page, text=f"RAW-Support aktiv: {raw_ext}",
                         text_color="gray").pack(anchor="w", padx=4)
        else:
            ctk.CTkLabel(page, text="RAW-Support: rawpy nicht installiert",
                         text_color="#c66666").pack(anchor="w", padx=4)

        hint = self._card(page, "Workflow")
        ctk.CTkLabel(hint.inner, justify="left", anchor="w", text=(
            "1. Light Frames hinzufügen (und optional Bias/Dark/Flat unter 'Kalibrierung')\n"
            "2. Unter 'Einstellungen' Alignment, Stacking und Ausgabe konfigurieren\n"
            "3. 'Stacking starten' — danach das Ergebnis unter 'Bildbearbeitung' weiter bearbeiten"
        )).pack(anchor="w")
        return page

    def _build_page_calibration(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color="transparent")

        card = self._card(page, "Kalibrierung")
        self.calib_enabled_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Kalibrierung durchführen (Dark/Flat/Bias)", self.calib_enabled_var)

        self.bias_listbox = self._file_list_card(page, "Bias Frames", 'bias', height=4, compact=True)
        self.dark_listbox = self._file_list_card(page, "Dark Frames", 'dark', height=4, compact=True)
        self.flat_listbox = self._file_list_card(page, "Flat Frames", 'flat', height=4, compact=True)

        lib = self._card(page, "Master-Bibliothek (Wiederverwendung)")
        self._button_row(lib.inner, [
            ("Master speichern...", self._save_master_to_library),
            ("Master laden...", self._load_master_from_library),
            ("Bibliothek anzeigen", self._show_library),
        ])

        self.master_bias_path_var = tk.StringVar(value="")
        self.master_dark_path_var = tk.StringVar(value="")
        self.master_flat_path_var = tk.StringVar(value="")
        for var in (self.master_bias_path_var, self.master_dark_path_var, self.master_flat_path_var):
            ctk.CTkLabel(lib.inner, textvariable=var, text_color="gray",
                         anchor="w").pack(anchor="w", pady=(4, 0))
        return page

    def _build_page_settings(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color="transparent")

        # --- Alignment ---
        card = self._card(page, "Alignment")
        self.align_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Alignment durchführen", self.align_var)
        self.align_method_var = tk.StringVar(value="stars")
        self._option_row(card.inner, "Methode:", self.align_method_var,
                         ["stars", "translation", "rotation"])
        self.num_stars_var = tk.IntVar(value=50)
        self._slider_row(card.inner, "Sterne (max):", self.num_stars_var, 10, 200, is_int=True)
        self.threshold_var = tk.DoubleVar(value=0.1)
        self._slider_row(card.inner, "Schwellenwert:", self.threshold_var, 0.01, 1.0, fmt="{:.2f}")
        self.max_angle_var = tk.DoubleVar(value=15.0)
        self._slider_row(card.inner, "Max. Rotation (°) — nur 'rotation':", self.max_angle_var, 1, 45, fmt="{:.0f}")
        ctk.CTkLabel(card.inner, text="'stars': Stern-Abgleich (Translation+Rotation+Skalierung) — empfohlen\n"
                                      "'translation': nur Verschiebung   'rotation': Winkelsuche um Bildmitte",
                     text_color="gray", justify="left", anchor="w").pack(anchor="w", pady=(4, 0))

        # --- Stacking ---
        card = self._card(page, "Stacking")
        self.stack_method_var = tk.StringVar(value="mean")
        self._option_row(card.inner, "Methode:", self.stack_method_var,
                         ["mean", "median", "sum", "sigma_clip", "winsorized_sigma_clip"])
        self.sigma_var = tk.DoubleVar(value=2.0)
        self._slider_row(card.inner, "Sigma (sigma_clip):", self.sigma_var, 1.0, 5.0, fmt="{:.1f}")
        self.normalize_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Ergebnis stretchen (Astro: schwarzer Himmel, Arcsinh)", self.normalize_var)
        self.bg_subtract_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Himmelshintergrund abziehen (Schwarzpunkt = Himmel)", self.bg_subtract_var)
        self.bg_percentile_var = tk.DoubleVar(value=25.0)
        self._slider_row(card.inner, "Hintergrund-Percentile:", self.bg_percentile_var, 1, 50, fmt="{:.0f}")
        self.white_percentile_var = tk.DoubleVar(value=99.9)
        self._slider_row(card.inner, "Weißpunkt-Percentile:", self.white_percentile_var, 90, 99.99, fmt="{:.2f}")

        # --- Drizzle ---
        card = self._card(page, "Drizzle (Auflösungs-Boost)")
        self.drizzle_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Drizzle aktivieren", self.drizzle_var)
        self.drizzle_scale_var = tk.DoubleVar(value=2.0)
        self._slider_row(card.inner, "Scale:", self.drizzle_scale_var, 1.0, 3.0, fmt="{:.1f}")
        self.drizzle_pixfrac_var = tk.DoubleVar(value=1.0)
        self._slider_row(card.inner, "Pixfrac:", self.drizzle_pixfrac_var, 0.3, 1.0, fmt="{:.1f}")

        # --- RAW ---
        card = self._card(page, "RAW / Debayering")
        self.raw_var = tk.BooleanVar(value=False)
        self._check(card.inner, "RAW-Debayering aktivieren", self.raw_var)
        self.bayer_var = tk.StringVar(value="RGGB")
        self._option_row(card.inner, "Bayer Pattern:", self.bayer_var,
                         ["RGGB", "BGGR", "GRBG", "GBRG"])
        self.debayer_method_var = tk.StringVar(value="vng")
        self._option_row(card.inner, "Methode:", self.debayer_method_var,
                         ["basic", "vng", "ea"])
        self.debayer_gray_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Zu Graustufen (Mono)", self.debayer_gray_var)

        # --- Qualität ---
        card = self._card(page, "Qualitätsfilter")
        self.quality_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Qualitätsfilter aktivieren", self.quality_var)
        self.quality_score_var = tk.DoubleVar(value=30.0)
        self._slider_row(card.inner, "Min. Score (0-100):", self.quality_score_var, 0, 100, fmt="{:.0f}")
        self.quality_fwhm_var = tk.DoubleVar(value=0.0)
        self._slider_row(card.inner, "Max. FWHM (0=aus):", self.quality_fwhm_var, 0, 20, fmt="{:.1f}")
        self.quality_stars_var = tk.IntVar(value=5)
        self._slider_row(card.inner, "Min. Sterne:", self.quality_stars_var, 0, 100, is_int=True)
        self._button_row(card.inner, [("Qualität jetzt analysieren", self._analyze_quality)])

        # --- Ausgabe ---
        card = self._card(page, "Ausgabe")
        self.output_format_var = tk.StringVar(value="tiff")
        self._option_row(card.inner, "Format:", self.output_format_var, ["tiff", "png", "fits"])
        self.stretch_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Stretching anwenden (Gamma)", self.stretch_var)
        self.gamma_var = tk.DoubleVar(value=1.0)
        self._slider_row(card.inner, "Gamma:", self.gamma_var, 0.5, 3.0, fmt="{:.1f}")

        # --- Start ---
        self.start_button = ctk.CTkButton(
            page, text="Stacking starten", height=44,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._start_processing,
            fg_color="#1f6aa5", hover_color="#2a7ab5")
        self.start_button.pack(fill="x", pady=(4, 20), padx=2)
        return page

    def _build_page_post(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color="transparent")

        card = self._card(page, "Nachbearbeitung nach dem Stacking")
        self.post_enabled_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Nachbearbeitung automatisch anwenden", self.post_enabled_var)
        ctk.CTkLabel(card.inner, text="Für interaktive Bearbeitung mit Live-Vorschau: "
                                      "Toolbar-Button 'Bildbearbeitung' verwenden.",
                     text_color="gray", anchor="w").pack(anchor="w", pady=(4, 0))

        card = self._card(page, "Hintergrund-Extraktion (Gradienten, Light Pollution)")
        self.post_bg_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Hintergrund extrahieren", self.post_bg_var)
        self.post_bg_scale_var = tk.IntVar(value=50)
        self._slider_row(card.inner, "Strukturgröße (px):", self.post_bg_scale_var, 10, 500, is_int=True)
        self.post_bg_method_var = tk.StringVar(value="median")
        self._option_row(card.inner, "Methode:", self.post_bg_method_var, ["median", "gaussian"])

        card = self._card(page, "Farbkalibrierung")
        self.post_color_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Hintergrund neutralisieren (RGB)", self.post_color_var)

        card = self._card(page, "Stretching")
        self.post_stretch_method_var = tk.StringVar(value="arcsinh")
        self._option_row(card.inner, "Methode:", self.post_stretch_method_var,
                         ["none", "linear", "gamma", "arcsinh", "histogram"])
        self.post_stretch_factor_var = tk.DoubleVar(value=10.0)
        self._slider_row(card.inner, "Stretch-Faktor (arcsinh):", self.post_stretch_factor_var, 1, 100, fmt="{:.0f}")
        self.post_gamma_var = tk.DoubleVar(value=2.2)
        self._slider_row(card.inner, "Gamma:", self.post_gamma_var, 0.5, 5.0, fmt="{:.1f}")
        self.post_target_bg_var = tk.DoubleVar(value=0.0)
        self._slider_row(card.inner, "Ziel-Hintergrund (0=aus):", self.post_target_bg_var, 0.0, 1.0, fmt="{:.2f}")

        card = self._card(page, "Vorschau & Berichte")
        self._button_row(card.inner, [
            ("Frame-Vorschau", self._show_frame_preview),
            ("Ergebnis-Vorschau", self._show_result_preview),
            ("Rauschbericht", self._show_noise_report),
            ("Bildbearbeitung", self._open_toolbox),
        ])
        return page

    def _build_page_advanced(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkScrollableFrame(parent, corner_radius=0, fg_color="transparent")

        card = self._card(page, "Qualitäts-Gewichtung")
        self.weight_quality_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Frames nach Qualitäts-Score gewichtet stacken", self.weight_quality_var)
        ctk.CTkLabel(card.inner, text="(Bessere Frames zählen stärker; aktiviert auch die Qualitätsanalyse)",
                     text_color="gray", anchor="w").pack(anchor="w")

        card = self._card(page, "Cosmetic Correction (Hot-/Cold-Pixel)")
        self.cosmetic_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Hot-/Cold-Pixel korrigieren", self.cosmetic_var)
        self.cosmetic_sigma_var = tk.DoubleVar(value=5.0)
        self._slider_row(card.inner, "Sigma:", self.cosmetic_sigma_var, 2.0, 10.0, fmt="{:.1f}")

        card = self._card(page, "Performance")
        self.max_workers_var = tk.IntVar(value=0)
        self._slider_row(card.inner, "Worker-Threads (0=auto):", self.max_workers_var, 0, 32, is_int=True)
        self.noise_report_var = tk.BooleanVar(value=True)
        self._check(card.inner, "Rauschbericht nach dem Stacking", self.noise_report_var)
        self.gpu_var = tk.BooleanVar(value=True)
        self._check(card.inner, "GPU-Beschleunigung (OpenCL)", self.gpu_var)
        self.gpu_info_var = tk.StringVar(value="GPU: wird erkannt...")
        ctk.CTkLabel(card.inner, textvariable=self.gpu_info_var, text_color="gray",
                     anchor="w").pack(anchor="w", pady=(4, 0))
        ctk.CTkLabel(card.inner, text="(beschleunigt Median/Sigma-Clip; Mean bleibt CPU)",
                     text_color="gray", anchor="w").pack(anchor="w")

        card = self._card(page, "HDR / Belichtungsreihen")
        self.hdr_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Belichtungsreihen gruppieren und kombinieren", self.hdr_var)
        ctk.CTkLabel(card.inner, text="(Erkennung über Metadaten oder Dateinamen, z.B. '_30s')",
                     text_color="gray", anchor="w").pack(anchor="w")

        card = self._card(page, "Comet-Stacking")
        self.comet_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Auf Kometen statt Sterne alignieren", self.comet_var)
        self.comet_x_var = tk.DoubleVar(value=0.0)
        self._entry_row(card.inner, "Komet X:", self.comet_x_var)
        self.comet_y_var = tk.DoubleVar(value=0.0)
        self._entry_row(card.inner, "Komet Y:", self.comet_y_var)
        self.comet_radius_var = tk.IntVar(value=100)
        self._slider_row(card.inner, "Radius (px):", self.comet_radius_var, 10, 1000, is_int=True)
        self._button_row(card.inner, [("Position im ersten Bild wählen...", self._pick_comet_position)])

        card = self._card(page, "Mosaik / Panels")
        self.mosaic_var = tk.BooleanVar(value=False)
        self._check(card.inner, "Frames automatisch in Panels gruppieren", self.mosaic_var)
        self.mosaic_threshold_var = tk.DoubleVar(value=0.6)
        self._slider_row(card.inner, "Panel-Schwelle (Anteil Bildbreite):",
                         self.mosaic_threshold_var, 0.1, 1.0, fmt="{:.1f}")
        return page

    def _build_page_batch(self, parent) -> ctk.CTkFrame:
        page = ctk.CTkFrame(parent, corner_radius=0, fg_color="transparent")
        page.grid_rowconfigure(0, weight=1)
        page.grid_columnconfigure(0, weight=1)

        card = ctk.CTkFrame(page, corner_radius=10, border_width=1, border_color="#3a3a3a")
        card.grid(row=0, column=0, sticky="nsew", padx=2, pady=(0, 10))
        card.grid_rowconfigure(1, weight=1)
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(card, text="Batch-Warteschlange",
                     font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        tree_frame = ctk.CTkFrame(card, fg_color="transparent")
        tree_frame.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 12))
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        columns = ("name", "status", "progress", "output")
        self.batch_tree = ttk.Treeview(tree_frame, columns=columns, show="headings",
                                       height=12, style="Dark.Treeview")
        self.batch_tree.heading("name", text="Job")
        self.batch_tree.heading("status", text="Status")
        self.batch_tree.heading("progress", text="Fortschritt")
        self.batch_tree.heading("output", text="Ausgabe")
        self.batch_tree.column("name", width=180)
        self.batch_tree.column("status", width=110)
        self.batch_tree.column("progress", width=90)
        self.batch_tree.column("output", width=320)
        self.batch_tree.grid(row=0, column=0, sticky="nsew")

        sb = make_dark_scrollbar(tree_frame, command=self.batch_tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.batch_tree.configure(yscrollcommand=sb.set)

        btn_frame = ctk.CTkFrame(page, fg_color="transparent")
        btn_frame.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for text, cmd in [
            ("Aktuelles Projekt hinzufügen", self._add_to_batch),
            ("Projektdatei hinzufügen", self._add_project_to_batch),
            ("Entfernen", self._remove_batch_job),
            ("Leeren", self._clear_batch),
        ]:
            ctk.CTkButton(btn_frame, text=text, width=200, height=32,
                          command=cmd).pack(side="left", padx=(0, 6))
        self.batch_start_btn = ctk.CTkButton(btn_frame, text="Batch Starten", width=130, height=32,
                                             command=self._start_batch,
                                             fg_color="#1f6aa5", hover_color="#2a7ab5")
        self.batch_start_btn.pack(side="left", padx=(18, 6))
        ctk.CTkButton(btn_frame, text="Stop", width=80, height=32,
                      command=self._stop_batch,
                      fg_color="#8a3b3b", hover_color="#a04a4a").pack(side="left", padx=6)

        self.batch_status_var = tk.StringVar(value="Bereit")
        ctk.CTkLabel(page, textvariable=self.batch_status_var, anchor="w").grid(
            row=2, column=0, sticky="w", pady=(4, 0))
        return page

    # ==================== DATEI-VERWALTUNG ====================

    def _add_files(self, frame_type: str):
        """Öffnet Dateidialog zum Hinzufügen von Bildern"""
        raw_filters = " ".join(f"*{ext}" for ext in RawLoader.get_raw_extensions())

        files = filedialog.askopenfilenames(
            title="Bilder auswählen",
            filetypes=[
                ("Alle unterstützten", f"*.fits *.fit *.fts *.tiff *.tif *.png *.jpg *.jpeg *.bmp {raw_filters}"),
                ("FITS", "*.fits *.fit *.fts"),
                ("TIFF", "*.tiff *.tif"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("RAW", raw_filters),
                ("Alle Dateien", "*.*"),
            ]
        )

        target_list = self._get_file_list(frame_type)
        listbox = self._get_listbox(frame_type)

        for f in files:
            if f not in target_list:
                target_list.append(f)
                listbox.insert(tk.END, Path(f).name)

        self._update_file_info()

    def _add_folder(self, frame_type: str):
        """Öffnet Ordnerdialog"""
        folder = filedialog.askdirectory(title="Ordner auswählen")
        if folder:
            from core.image_loader import ImageLoader
            files = ImageLoader.get_supported_files(folder)
            for ext in RawLoader.get_raw_extensions():
                files.extend(str(p) for p in Path(folder).glob(f"*{ext}"))
                files.extend(str(p) for p in Path(folder).glob(f"*{ext.upper()}"))

            target_list = self._get_file_list(frame_type)
            listbox = self._get_listbox(frame_type)

            for f in sorted(files):
                if f not in target_list:
                    target_list.append(f)
                    listbox.insert(tk.END, Path(f).name)

            self._update_file_info()

    def _remove_selected(self, frame_type: str):
        """Entfernt ausgewählte Dateien"""
        listbox = self._get_listbox(frame_type)
        target_list = self._get_file_list(frame_type)

        selection = listbox.curselection()
        for index in reversed(selection):
            listbox.delete(index)
            if index < len(target_list):
                del target_list[index]

        self._update_file_info()

    def _clear_files(self, frame_type: str):
        """Löscht alle Dateien des Typs"""
        listbox = self._get_listbox(frame_type)
        listbox.delete(0, tk.END)

        target_list = self._get_file_list(frame_type)
        target_list.clear()

        self._update_file_info()

    def _get_file_list(self, frame_type: str) -> List[str]:
        """Gibt die entsprechende Dateiliste zurück"""
        if frame_type == 'light':
            return self.light_files
        elif frame_type == 'bias':
            return self.bias_files
        elif frame_type == 'dark':
            return self.dark_files
        elif frame_type == 'flat':
            return self.flat_files
        return self.light_files

    def _get_listbox(self, frame_type: str) -> tk.Listbox:
        """Gibt die entsprechende Listbox zurück"""
        if frame_type == 'light':
            return self.light_listbox
        elif frame_type == 'bias':
            return self.bias_listbox
        elif frame_type == 'dark':
            return self.dark_listbox
        elif frame_type == 'flat':
            return self.flat_listbox
        return self.light_listbox

    def _update_file_info(self):
        """Aktualisiert die Info-Anzeigen"""
        # Ausgeschlossene Frames pflegen, die nicht mehr in der Liste sind
        if self.excluded_lights:
            self.excluded_lights = {f for f in self.excluded_lights
                                    if f in self.light_files}
        n_ex = len(self.excluded_lights)
        text = f"{len(self.light_files)} Light Frames"
        if n_ex:
            text += f"  ({n_ex} ausgeschlossen)"
        self.light_info_var.set(text)

    # ==================== Blink-Comparator ====================

    def _open_blink(self):
        """Öffnet den Blink-Comparator über die Light Frames"""
        if not self.light_files:
            messagebox.showinfo("Keine Frames",
                                "Bitte fügen Sie zuerst Light Frames hinzu.")
            return
        from gui.blink_dialog import BlinkDialog
        BlinkDialog(self.root, self.light_files, set(self.excluded_lights),
                    on_change=self._on_blink_change)

    def _on_blink_change(self, excluded: Set[str]):
        """Callback aus dem Blink-Dialog: Ausschlussmenge übernehmen"""
        self.excluded_lights = set(excluded)
        self._refresh_light_marks()
        self._update_file_info()
        self._log.info("Blink: %d Frame(s) ausgeschlossen", len(self.excluded_lights))

    def _refresh_light_marks(self):
        """Markiert ausgeschlossene Frames in der Light-Listbox"""
        try:
            for i, f in enumerate(self.light_files):
                if f in self.excluded_lights:
                    self.light_listbox.itemconfig(i, foreground="#c66666")
                else:
                    self.light_listbox.itemconfig(i, foreground=LISTBOX_FG)
        except Exception:
            pass

    # ==================== Autosave / Crash-Recovery ====================

    def _has_user_content(self) -> bool:
        return bool(self.light_files or self.bias_files
                    or self.dark_files or self.flat_files)

    def _autosave_tick(self):
        """Speichert bei Änderungen automatisch ein Backup (alle 30 s)"""
        try:
            if not self.processing and self._has_user_content():
                self._sync_ui_to_project()
                text = json.dumps(self.current_project.to_dict(),
                                  ensure_ascii=False)
                if text != self._last_autosave_json:
                    with open(self._autosave_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    self._last_autosave_json = text
                    self._log.debug("Autosave geschrieben")
        except Exception as e:
            self._log.warning("Autosave fehlgeschlagen: %s", e)
        try:
            self.root.after(30000, self._autosave_tick)
        except Exception:
            pass

    def _offer_autosave_restore(self):
        """Bietet beim Start die Wiederherstellung eines Autosaves an"""
        try:
            if not self._autosave_path.exists() or self._has_user_content():
                return
            if messagebox.askyesno(
                    "Autosave gefunden",
                    "Es wurde ein automatisches Backup der letzten Session\n"
                    "gefunden. Möchten Sie es wiederherstellen?"):
                project = ProjectManager.load_project(str(self._autosave_path))
                if project is not None:
                    self.current_project = project
                    self._load_project_to_ui(project)
                    self.status_var.set("Autosave wiederhergestellt")
                    self._log.info("Autosave wiederhergestellt")
        except Exception as e:
            self._log.warning("Autosave-Wiederherstellung fehlgeschlagen: %s", e)

    def _clear_autosave(self):
        """Löscht das Autosave-Backup (nach erfolgreichem Speichern/Beenden)"""
        self._last_autosave_json = ""
        try:
            if self._autosave_path.exists():
                self._autosave_path.unlink()
        except Exception:
            pass

    def _on_close(self):
        """Fenster schließen: bei laufender Verarbeitung nachfragen,
        Autosave aufräumen"""
        if self.processing:
            if not messagebox.askyesno(
                    "Verarbeitung läuft",
                    "Die Verarbeitung läuft noch. Wirklich beenden?"):
                return
        self._log.info("Anwendung wird beendet")
        self._clear_autosave()
        self.root.destroy()

    # ==================== PROJEKT ====================

    def _new_project(self):
        """Erstellt ein neues Projekt"""
        self.current_project = Project(name="Neues Projekt")
        self.excluded_lights = set()
        self._clear_all_files()
        self._clear_autosave()
        self.status_var.set("Neues Projekt erstellt")

    def _open_project(self):
        """Öffnet ein Projekt"""
        filepath = filedialog.askopenfilename(
            title="Projekt öffnen",
            filetypes=ProjectManager.get_file_filter()
        )
        if not filepath:
            return

        project = ProjectManager.load_project(filepath)
        if project:
            self.current_project = project
            self._load_project_to_ui(project)
            self.status_var.set(f"Projekt geladen: {project.name}")
        else:
            messagebox.showerror("Fehler", "Projekt konnte nicht geladen werden.")

    def _save_project(self):
        """Speichert das aktuelle Projekt"""
        if self.current_project.project_path:
            self._sync_ui_to_project()
            if ProjectManager.save_project(self.current_project, self.current_project.project_path):
                self._clear_autosave()
                self.status_var.set(f"Projekt gespeichert: {self.current_project.name}")
            else:
                messagebox.showerror("Fehler", "Projekt konnte nicht gespeichert werden.")
        else:
            self._save_project_as()

    def _save_project_as(self):
        """Speichert das Projekt unter neuem Namen"""
        filepath = filedialog.asksaveasfilename(
            title="Projekt speichern als",
            defaultextension=".pnb",
            filetypes=ProjectManager.get_file_filter()
        )
        if not filepath:
            return

        self._sync_ui_to_project()
        if ProjectManager.save_project(self.current_project, filepath):
            self._clear_autosave()
            self.status_var.set(f"Projekt gespeichert: {filepath}")
        else:
            messagebox.showerror("Fehler", "Projekt konnte nicht gespeichert werden.")

    def _sync_ui_to_project(self):
        """Synchronisiert UI-Einstellungen zum Projekt"""
        p = self.current_project
        p.light_files = self.light_files.copy()
        p.excluded_light_files = sorted(
            f for f in self.excluded_lights if f in self.light_files)

        s = p.settings
        s.align_enabled = self.align_var.get()
        s.align_method = self.align_method_var.get()
        s.align_num_stars = self.num_stars_var.get()
        s.align_threshold = self.threshold_var.get()
        s.align_max_angle = self.max_angle_var.get()

        s.stack_method = self.stack_method_var.get()
        s.stack_sigma = self.sigma_var.get()
        s.stack_normalize = self.normalize_var.get()
        s.stack_background_subtract = self.bg_subtract_var.get()
        s.stack_background_percentile = self.bg_percentile_var.get()
        s.stack_white_percentile = self.white_percentile_var.get()

        s.calibration_enabled = self.calib_enabled_var.get()
        s.bias_files = self.bias_files.copy()
        s.dark_files = self.dark_files.copy()
        s.flat_files = self.flat_files.copy()
        s.master_bias_file = self.master_bias_path_var.get()
        s.master_dark_file = self.master_dark_path_var.get()
        s.master_flat_file = self.master_flat_path_var.get()

        s.raw_enabled = self.raw_var.get()
        s.bayer_pattern = self.bayer_var.get()
        s.debayer_method = self.debayer_method_var.get()
        s.debayer_to_grayscale = self.debayer_gray_var.get()

        s.quality_filter_enabled = self.quality_var.get()
        s.quality_min_score = self.quality_score_var.get()
        s.quality_max_fwhm = self.quality_fwhm_var.get()
        s.quality_min_stars = self.quality_stars_var.get()

        s.drizzle_enabled = self.drizzle_var.get()
        s.drizzle_scale = self.drizzle_scale_var.get()
        s.drizzle_pixfrac = self.drizzle_pixfrac_var.get()

        s.output_format = self.output_format_var.get()
        s.output_stretch = self.stretch_var.get()
        s.output_gamma = self.gamma_var.get()

        s.weight_by_quality = self.weight_quality_var.get()

        s.cosmetic_enabled = self.cosmetic_var.get()
        s.cosmetic_sigma = self.cosmetic_sigma_var.get()

        s.post_enabled = self.post_enabled_var.get()
        s.post_background_extraction = self.post_bg_var.get()
        s.post_background_scale = self.post_bg_scale_var.get()
        s.post_background_method = self.post_bg_method_var.get()
        s.post_color_calibration = self.post_color_var.get()
        s.post_stretch_method = self.post_stretch_method_var.get()
        s.post_stretch_factor = self.post_stretch_factor_var.get()
        s.post_gamma = self.post_gamma_var.get()
        s.post_target_background = self.post_target_bg_var.get()

        s.hdr_enabled = self.hdr_var.get()

        s.comet_enabled = self.comet_var.get()
        s.comet_x = self.comet_x_var.get()
        s.comet_y = self.comet_y_var.get()
        s.comet_radius = self.comet_radius_var.get()

        s.mosaic_enabled = self.mosaic_var.get()
        s.mosaic_panel_threshold = self.mosaic_threshold_var.get()

        s.max_workers = self.max_workers_var.get()
        s.noise_report = self.noise_report_var.get()
        s.gpu_enabled = self.gpu_var.get()

    def _load_project_to_ui(self, project: Project):
        """Lädt Projekt-Einstellungen in die UI"""
        self._clear_all_files()

        for f in project.light_files:
            self.light_files.append(f)
            self.light_listbox.insert(tk.END, Path(f).name)

        self.excluded_lights = set(project.excluded_light_files)
        self._refresh_light_marks()

        for f in project.settings.bias_files:
            self.bias_files.append(f)
            self.bias_listbox.insert(tk.END, Path(f).name)

        for f in project.settings.dark_files:
            self.dark_files.append(f)
            self.dark_listbox.insert(tk.END, Path(f).name)

        for f in project.settings.flat_files:
            self.flat_files.append(f)
            self.flat_listbox.insert(tk.END, Path(f).name)

        s = project.settings
        self.align_var.set(s.align_enabled)
        self.align_method_var.set(s.align_method)
        self.num_stars_var.set(s.align_num_stars)
        self.threshold_var.set(s.align_threshold)
        self.max_angle_var.set(s.align_max_angle)

        self.stack_method_var.set(s.stack_method)
        self.sigma_var.set(s.stack_sigma)
        self.normalize_var.set(s.stack_normalize)
        self.bg_subtract_var.set(s.stack_background_subtract)
        self.bg_percentile_var.set(s.stack_background_percentile)
        self.white_percentile_var.set(s.stack_white_percentile)

        self.calib_enabled_var.set(s.calibration_enabled)
        self.master_bias_path_var.set(s.master_bias_file)
        self.master_dark_path_var.set(s.master_dark_file)
        self.master_flat_path_var.set(s.master_flat_file)
        self._update_master_path_labels()

        self.raw_var.set(s.raw_enabled)
        self.bayer_var.set(s.bayer_pattern)
        self.debayer_method_var.set(s.debayer_method)
        self.debayer_gray_var.set(s.debayer_to_grayscale)

        self.quality_var.set(s.quality_filter_enabled)
        self.quality_score_var.set(s.quality_min_score)
        self.quality_fwhm_var.set(s.quality_max_fwhm)
        self.quality_stars_var.set(s.quality_min_stars)

        self.drizzle_var.set(s.drizzle_enabled)
        self.drizzle_scale_var.set(s.drizzle_scale)
        self.drizzle_pixfrac_var.set(s.drizzle_pixfrac)

        self.output_format_var.set(s.output_format)
        self.stretch_var.set(s.output_stretch)
        self.gamma_var.set(s.output_gamma)

        self.weight_quality_var.set(s.weight_by_quality)

        self.cosmetic_var.set(s.cosmetic_enabled)
        self.cosmetic_sigma_var.set(s.cosmetic_sigma)

        self.post_enabled_var.set(s.post_enabled)
        self.post_bg_var.set(s.post_background_extraction)
        self.post_bg_scale_var.set(s.post_background_scale)
        self.post_bg_method_var.set(s.post_background_method)
        self.post_color_var.set(s.post_color_calibration)
        self.post_stretch_method_var.set(s.post_stretch_method)
        self.post_stretch_factor_var.set(s.post_stretch_factor)
        self.post_gamma_var.set(s.post_gamma)
        self.post_target_bg_var.set(s.post_target_background)

        self.hdr_var.set(s.hdr_enabled)

        self.comet_var.set(s.comet_enabled)
        self.comet_x_var.set(s.comet_x)
        self.comet_y_var.set(s.comet_y)
        self.comet_radius_var.set(s.comet_radius)

        self.mosaic_var.set(s.mosaic_enabled)
        self.mosaic_threshold_var.set(s.mosaic_panel_threshold)

        self.max_workers_var.set(s.max_workers)
        self.noise_report_var.set(s.noise_report)
        self.gpu_var.set(s.gpu_enabled)

        self._update_file_info()

    def _clear_all_files(self):
        """Löscht alle Dateilisten"""
        for ft in ['light', 'bias', 'dark', 'flat']:
            self._clear_files(ft)

    # ==================== VERARBEITUNG ====================

    def _start_processing(self):
        """Startet die Verarbeitung"""
        if self.processing:
            return

        if not self.light_files:
            messagebox.showwarning("Keine Bilder", "Bitte fügen Sie zuerst Light Frames hinzu.")
            return

        usable = [f for f in self.light_files if f not in self.excluded_lights]
        if not usable:
            messagebox.showwarning(
                "Alle Frames ausgeschlossen",
                "Alle Light Frames sind im Blink-Comparator ausgeschlossen.\n"
                "Bitte schließen Sie mindestens einen Frame wieder ein.")
            return

        output_file = filedialog.asksaveasfilename(
            title="Ergebnis speichern als",
            defaultextension=f".{self.output_format_var.get()}",
            filetypes=[
                ("TIFF", "*.tiff"),
                ("PNG", "*.png"),
                ("FITS", "*.fits"),
                ("Alle Dateien", "*.*"),
            ]
        )
        if not output_file:
            return

        self._sync_ui_to_project()

        self.processing = True
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress_bar.set(0)
        self._eta_start_time = time.time()
        self._eta_last_current = 0
        self._eta_last_total = 0

        thread = threading.Thread(
            target=self._process_thread,
            args=(output_file,),
            daemon=True
        )
        thread.start()

    def _cancel_processing(self):
        """Bricht die laufende Verarbeitung ab"""
        if self.active_processor is not None:
            self.active_processor.request_cancel()
            self.status_var.set("Abbruch angefordert...")
            self.cancel_button.configure(state="disabled")

    def _process_thread(self, output_file: str):
        """Verarbeitung im Hintergrund-Thread"""
        self._log.info("Verarbeitung gestartet: %d Light Frames (%d ausgeschlossen) -> %s",
                       len(self.light_files), len(self.excluded_lights), output_file)
        try:
            processor = StackingProcessor()
            processor.set_status_callback(self._on_status_update)
            processor.set_progress_callback(self._on_progress_update)
            self.active_processor = processor

            success = processor.process_project(
                project=self.current_project,
                output_path=output_file,
            )

            self.last_processor = processor
            self._log.info("Verarbeitung beendet: success=%s", success)

            report = processor.get_quality_report()

            if processor.noise_comparison:
                from core.noise import format_noise_report
                report += "\n\n" + format_noise_report(processor.noise_comparison)

            self.ui_queue.put(('done', success, output_file, report))

        except Exception as e:
            self._log.exception("Verarbeitung fehlgeschlagen")
            self.ui_queue.put(('error', str(e), None, None))
        finally:
            self.active_processor = None

    def _analyze_quality(self):
        """Analysiert die Bildqualität"""
        if not self.light_files:
            messagebox.showwarning("Keine Bilder", "Bitte fügen Sie zuerst Light Frames hinzu.")
            return

        self.status_var.set("Analysiere Bildqualität...")

        def analyze_thread():
            try:
                processor = StackingProcessor()
                processor.set_status_callback(self._on_status_update)
                processor.set_progress_callback(self._on_progress_update)

                processor.load_images(self.light_files)
                processor.analyze_quality()
                report = processor.get_quality_report()

                self.ui_queue.put(('quality_report', report, None, None))
            except Exception as e:
                self.ui_queue.put(('error', str(e), None, None))

        threading.Thread(target=analyze_thread, daemon=True).start()

    # ==================== BATCH ====================

    def _add_to_batch(self):
        """Fügt aktuelles Projekt zur Batch hinzu"""
        if not self.light_files:
            messagebox.showwarning("Keine Bilder", "Bitte fügen Sie zuerst Light Frames hinzu.")
            return

        usable = [f for f in self.light_files if f not in self.excluded_lights]
        if not usable:
            messagebox.showwarning(
                "Alle Frames ausgeschlossen",
                "Alle Light Frames sind im Blink-Comparator ausgeschlossen.\n"
                "Bitte schließen Sie mindestens einen Frame wieder ein.")
            return

        output_file = filedialog.asksaveasfilename(
            title="Ausgabepfad für Batch-Job",
            defaultextension=f".{self.output_format_var.get()}",
        )
        if not output_file:
            return

        self._sync_ui_to_project()

        job = self.batch_queue.add_job(
            project=self.current_project,
            output_path=output_file,
        )

        self.batch_tree.insert("", tk.END, iid=job.id, values=(
            job.name, job.status.value, "0%", output_file,
        ))

        self._update_batch_status()

    def _add_project_to_batch(self):
        """Fügt Projektdatei zur Batch hinzu"""
        project_file = filedialog.askopenfilename(
            title="Projektdatei auswählen",
            filetypes=ProjectManager.get_file_filter()
        )
        if not project_file:
            return

        output_file = filedialog.asksaveasfilename(
            title="Ausgabepfad",
            defaultextension=".tiff",
        )
        if not output_file:
            return

        job = self.batch_queue.add_project_file(project_file, output_file)
        if job:
            self.batch_tree.insert("", tk.END, iid=job.id, values=(
                job.name, job.status.value, "0%", output_file,
            ))
            self._update_batch_status()
        else:
            messagebox.showerror("Fehler", "Projekt konnte nicht geladen werden.")

    def _remove_batch_job(self):
        """Entfernt ausgewählten Batch-Job"""
        selection = self.batch_tree.selection()
        for item in selection:
            self.batch_queue.remove_job(item)
            self.batch_tree.delete(item)
        self._update_batch_status()

    def _clear_batch(self):
        """Leert die Batch-Warteschlange"""
        self.batch_queue.clear_pending()
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        self._update_batch_status()

    def _start_batch(self):
        """Startet die Batch-Verarbeitung"""
        if not self.batch_queue.jobs:
            messagebox.showwarning("Leere Warteschlange", "Keine Jobs in der Warteschlange.")
            return

        self.batch_queue.start()
        self.batch_start_btn.configure(state="disabled")
        self._update_batch_status()

    def _stop_batch(self):
        """Stoppt die Batch-Verarbeitung"""
        self.batch_queue.stop()
        self.batch_queue.cancel_current()
        self.batch_start_btn.configure(state="normal")
        self._update_batch_status()

    def _update_batch_status(self):
        """Aktualisiert Batch-Statusanzeige"""
        status = self.batch_queue.get_status()
        self.batch_status_var.set(
            f"Jobs: {status['total']} | Wartend: {status['pending']} | "
            f"Fertig: {status['completed']} | Fehlgeschlagen: {status['failed']}"
        )

    def _on_batch_job_completed(self, job: BatchJob):
        """Callback wenn ein Batch-Job fertig ist"""
        self.ui_queue.put(('batch_job_done', job, None, None))

    def _on_batch_queue_completed(self):
        """Callback wenn die gesamte Batch fertig ist"""
        self.ui_queue.put(('batch_complete', None, None, None))

    # ==================== CALLBACKS & UI UPDATES ====================

    def _on_status_update(self, message: str):
        """Callback für Statusupdates (thread-sicher)"""
        self.ui_queue.put(('status', message, None, None))

    def _on_progress_update(self, current: int, total: int, message: str):
        """Callback für Fortschrittsupdates (thread-sicher, mit ETA)"""
        percent = (current / total * 100) if total > 0 else 0

        eta_text = ""
        now = time.time()
        if total != self._eta_last_total or current < self._eta_last_current:
            self._eta_start_time = now
            self._eta_last_total = total
        self._eta_last_current = current

        if current > 0 and total > current:
            elapsed = now - self._eta_start_time
            if elapsed > 0.5:
                rate = current / elapsed
                if rate > 0:
                    remaining = (total - current) / rate
                    eta_text = f" — noch ca. {self._format_duration(remaining)}"

        self.ui_queue.put(('progress', percent, message + eta_text, None))

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Formatiert Sekunden als M:SS oder H:MM:SS"""
        seconds = int(max(0, seconds))
        if seconds >= 3600:
            return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d} h"
        return f"{seconds // 60}:{seconds % 60:02d} min"

    def _poll_queue(self):
        """Fragt die UI-Queue ab (thread-sicher)"""
        try:
            while True:
                msg_type, value, extra, extra2 = self.ui_queue.get_nowait()

                if msg_type == 'status':
                    self.status_var.set(value)

                elif msg_type == 'progress':
                    self.progress_bar.set(max(0.0, min(1.0, value / 100.0)))
                    if extra:
                        self.status_var.set(extra)

                elif msg_type == 'done':
                    success, output_file, report = value, extra, extra2
                    self.processing = False
                    self.start_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")

                    if success:
                        msg = f"Stacking erfolgreich!\n\nGespeichert als:\n{output_file}"
                        if report and ("QUALITÄTSBERICHT" in report or "RAUSCH" in report):
                            msg += f"\n\n{report}"
                        messagebox.showinfo("Fertig", msg)
                    else:
                        messagebox.showerror("Fehler", "Stacking fehlgeschlagen oder abgebrochen.")

                elif msg_type == 'error':
                    self.processing = False
                    self.start_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    messagebox.showerror("Fehler", f"Ein Fehler ist aufgetreten:\n{value}")

                elif msg_type == 'quality_report':
                    self._show_text_window("Qualitätsbericht", value)

                elif msg_type == 'preview_image':
                    title, data, mode = value
                    if mode == 'comet':
                        self._display_image(title, data,
                                            on_click=self._on_comet_position_picked)
                    else:
                        self._display_image(title, data)

                elif msg_type == 'gpu_info':
                    self.gpu_info_var.set(f"GPU: {value}")

                elif msg_type == 'batch_job_done':
                    job = value
                    if self.batch_tree.exists(job.id):
                        self.batch_tree.item(job.id, values=(
                            job.name, job.status.value,
                            f"{job.progress:.0f}%", job.output_path,
                        ))
                    self._update_batch_status()

                elif msg_type == 'batch_complete':
                    self.batch_start_btn.configure(state="normal")
                    messagebox.showinfo("Batch fertig", "Alle Batch-Jobs wurden verarbeitet.")
                    self._update_batch_status()

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    # ==================== VISUALISIERUNG & BIBLIOTHEK ====================

    def _update_master_path_labels(self):
        """Aktualisiert die Anzeigen der geladenen Master-Pfade"""
        for frame_type, var in (('Bias', self.master_bias_path_var),
                                ('Dark', self.master_dark_path_var),
                                ('Flat', self.master_flat_path_var)):
            path = var.get()
            if path and not path.startswith(frame_type):
                var.set(f"{frame_type}-Master: {Path(path).name}")
            elif not path:
                var.set("")

    def _load_first_light_frame(self) -> Optional[object]:
        """Lädt das erste Light-Frame (für Vorschau/Comet-Picker)"""
        if not self.light_files:
            return None

        fp = self.light_files[0]
        try:
            if RawLoader.is_raw_file(fp) and RAWPY_AVAILABLE:
                data, _ = RawLoader.load_raw(fp, half_size=True)
            else:
                from core.image_loader import ImageLoader
                data, _ = ImageLoader.load_image(fp)
            return data
        except Exception as e:
            self.ui_queue.put(('error', f"Bild konnte nicht geladen werden: {e}", None, None))
            return None

    def _display_image(self, title: str, array, on_click=None):
        """Zeigt ein Bild-Array in einem Fenster (mit optionalem Klick-Handler)"""
        import numpy as np

        img = np.asarray(array, dtype=np.float32)
        if len(img.shape) == 3 and img.shape[2] == 3:
            display = np.zeros_like(img)
            for c in range(3):
                channel = img[:, :, c]
                p_low, p_high = np.percentile(channel, (0.5, 99.5))
                display[:, :, c] = np.clip((channel - p_low) / (p_high - p_low + 1e-10), 0, 1)
            display = (display * 255).astype(np.uint8)
        else:
            if len(img.shape) == 3:
                img = np.mean(img, axis=2)
            p_low, p_high = np.percentile(img, (0.5, 99.5))
            display = np.clip((img - p_low) / (p_high - p_low + 1e-10), 0, 1)
            display = (display * 255).astype(np.uint8)

        h, w = display.shape[:2]
        max_size = 900
        scale = min(1.0, max_size / max(h, w))
        if scale < 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            pil_img = Image.fromarray(display).resize((new_w, new_h), Image.LANCZOS)
        else:
            pil_img = Image.fromarray(display)

        win = ctk.CTkToplevel(self.root)
        win.title(title)

        photo = ImageTk.PhotoImage(pil_img)
        label = tk.Label(win, image=photo, bg="#1a1a1a", borderwidth=0, highlightthickness=0)
        label.image = photo
        label.pack(padx=10, pady=10)

        if on_click is not None:
            def handle_click(event):
                orig_x = event.x / scale
                orig_y = event.y / scale
                on_click(orig_x, orig_y)

            label.bind("<Button-1>", handle_click)
            ctk.CTkLabel(win, text="Klicken um Position zu wählen").pack(pady=(0, 10))

    def _show_frame_preview(self):
        """Zeigt eine Vorschau des ersten Light-Frames"""
        if not self.light_files:
            messagebox.showwarning("Keine Bilder", "Bitte fügen Sie zuerst Light Frames hinzu.")
            return

        self.status_var.set("Lade Vorschau...")

        def load_thread():
            data = self._load_first_light_frame()
            if data is not None:
                self.ui_queue.put(('preview_image', ("Frame-Vorschau", data, 'normal'), None, None))

        threading.Thread(target=load_thread, daemon=True).start()

    def _show_result_preview(self):
        """Zeigt eine Vorschau des letzten Stacking-Ergebnisses"""
        if self.last_processor is None or self.last_processor.result is None:
            messagebox.showinfo("Kein Ergebnis",
                                "Noch kein Stacking-Ergebnis vorhanden.\n\nFühren Sie zuerst ein Stacking durch.")
            return

        self._display_image("Ergebnis-Vorschau", self.last_processor.result)

    def _show_noise_report(self):
        """Zeigt den Rauschbericht des letzten Laufs"""
        if self.last_processor is None or self.last_processor.noise_comparison is None:
            messagebox.showinfo("Kein Bericht",
                                "Noch kein Rauschbericht vorhanden.\n\nAktivieren Sie 'Rauschbericht' unter 'Erweitert' und führen Sie ein Stacking durch.")
            return

        from core.noise import format_noise_report
        report = format_noise_report(self.last_processor.noise_comparison)
        self._show_text_window("Rauschbericht", report)

    def _show_text_window(self, title: str, text: str):
        """Zeigt Text in einem Fenster"""
        win = ctk.CTkToplevel(self.root)
        win.title(title)
        win.geometry("780x540")

        textbox = ctk.CTkTextbox(win, wrap="none", font=("Consolas", 12))
        textbox.pack(fill="both", expand=True, padx=12, pady=12)
        textbox.insert("end", text)
        textbox.configure(state="disabled")

    def _pick_comet_position(self):
        """Lässt den Benutzer die Kometenposition im ersten Bild auswählen"""
        if not self.light_files:
            messagebox.showwarning("Keine Bilder", "Bitte fügen Sie zuerst Light Frames hinzu.")
            return

        self.status_var.set("Lade Bild für Comet-Position...")

        def load_thread():
            data = self._load_first_light_frame()
            if data is not None:
                self.ui_queue.put(('preview_image', ("Kometenposition wählen", data, 'comet'), None, None))

        threading.Thread(target=load_thread, daemon=True).start()

    def _on_comet_position_picked(self, x: float, y: float):
        """Callback wenn der Benutzer eine Kometenposition geklickt hat"""
        self.comet_x_var.set(round(x, 1))
        self.comet_y_var.set(round(y, 1))
        self.status_var.set(f"Kometenposition: X={x:.1f}, Y={y:.1f}")

    # ==================== MASTER-BIBLIOTHEK ====================

    def _save_master_to_library(self):
        """Speichert einen Master-Frame in der Bibliothek"""
        processor = self.last_processor

        if processor is None or not any([
            processor.calibrator.master_bias is not None,
            processor.calibrator.master_dark is not None,
            processor.calibrator.master_flat is not None,
        ]):
            messagebox.showinfo("Keine Master vorhanden",
                                "Noch keine Master-Frames vorhanden.\n\n"
                                "Führen Sie zuerst ein Stacking mit Kalibrierung durch\n"
                                "oder laden Sie Bias/Dark/Flat-Frames unter 'Kalibrierung'.")
            return

        win = ctk.CTkToplevel(self.root)
        win.title("Master speichern")
        win.geometry("420x280")

        ctk.CTkLabel(win, text="Welchen Master möchten Sie speichern?").pack(pady=(16, 8))

        choice = tk.StringVar(value="dark")
        if processor.calibrator.master_bias is not None:
            ctk.CTkRadioButton(win, text="Master-Bias", variable=choice, value="bias").pack(anchor="w", padx=30)
        if processor.calibrator.master_dark is not None:
            ctk.CTkRadioButton(win, text="Master-Dark", variable=choice, value="dark").pack(anchor="w", padx=30)
        if processor.calibrator.master_flat is not None:
            ctk.CTkRadioButton(win, text="Master-Flat", variable=choice, value="flat").pack(anchor="w", padx=30)

        ctk.CTkLabel(win, text="Name (optional):").pack(pady=(12, 2))
        name_var = tk.StringVar(value="")
        ctk.CTkEntry(win, textvariable=name_var, width=240).pack()

        def do_save():
            frame_type = choice.get()
            name = name_var.get().strip() or None

            data = {
                'bias': processor.calibrator.master_bias,
                'dark': processor.calibrator.master_dark,
                'flat': processor.calibrator.master_flat,
            }[frame_type]

            if data is None:
                messagebox.showwarning("Fehler", f"Kein Master-{frame_type} vorhanden.")
                return

            metadata = {
                'source': 'PixelNebula',
                'num_frames': {
                    'bias': len(processor.calibrator.bias_frames),
                    'dark': len(processor.calibrator.dark_frames),
                    'flat': len(processor.calibrator.flat_frames),
                }[frame_type],
            }

            path = self.master_library.save_master(frame_type, data, metadata, name)
            if path:
                messagebox.showinfo("Gespeichert", f"Master gespeichert:\n{path}")
                win.destroy()
            else:
                messagebox.showerror("Fehler", "Master konnte nicht gespeichert werden.")

        ctk.CTkButton(win, text="Speichern", command=do_save).pack(pady=16)

    def _load_master_from_library(self):
        """Lädt einen Master-Frame aus der Bibliothek"""
        entries = self.master_library.list_masters()

        if not entries:
            messagebox.showinfo("Bibliothek leer",
                                "Die Master-Bibliothek ist noch leer.\n\n"
                                "Speichern Sie zuerst einen Master aus einem Lauf.")
            return

        win = ctk.CTkToplevel(self.root)
        win.title("Master laden")
        win.geometry("680x420")

        tree_frame = ctk.CTkFrame(win, fg_color="transparent")
        tree_frame.pack(fill="both", expand=True, padx=12, pady=12)

        columns = ("type", "name", "created", "shape")
        tree = ttk.Treeview(tree_frame, columns=columns, show="headings", style="Dark.Treeview")
        tree.heading("type", text="Typ")
        tree.heading("name", text="Name")
        tree.heading("created", text="Erstellt")
        tree.heading("shape", text="Größe")
        tree.column("type", width=70)
        tree.column("name", width=200)
        tree.column("created", width=160)
        tree.column("shape", width=110)
        tree.pack(side="left", fill="both", expand=True)

        sb = make_dark_scrollbar(tree_frame, command=tree.yview)
        sb.pack(side="right", fill="y")
        tree.configure(yscrollcommand=sb.set)

        for i, entry in enumerate(entries):
            tree.insert("", tk.END, iid=str(i), values=(
                entry.get('frame_type', '?'),
                entry.get('name', '?'),
                entry.get('created', '?')[:19].replace('T', ' '),
                str(entry.get('shape', '?')),
            ))

        def do_load():
            selection = tree.selection()
            if not selection:
                return

            entry = entries[int(selection[0])]
            frame_type = entry.get('frame_type', '')
            path = entry.get('path', '')

            if frame_type == 'bias':
                self.master_bias_path_var.set(path)
            elif frame_type == 'dark':
                self.master_dark_path_var.set(path)
            elif frame_type == 'flat':
                self.master_flat_path_var.set(path)

            self.calib_enabled_var.set(True)
            self._update_master_path_labels()

            self.status_var.set(f"Master-{frame_type} geladen: {Path(path).name}")
            win.destroy()

        ctk.CTkButton(win, text="Laden", command=do_load).pack(pady=(0, 12))

    def _show_library(self):
        """Zeigt den Inhalt der Master-Bibliothek"""
        entries = self.master_library.list_masters()

        lines = ["=" * 80, "MASTER-BIBLIOTHEK", "=" * 80]
        lines.append(f"Speicherort: {self.master_library.library_dir}")
        lines.append("")

        if not entries:
            lines.append("(leer)")
        else:
            lines.append(f"{'Typ':<8} {'Name':<25} {'Erstellt':<20} {'Größe':<15}")
            lines.append("-" * 80)
            for e in entries:
                lines.append(f"{e.get('frame_type', '?'):<8} "
                             f"{e.get('name', '?'):<25} "
                             f"{e.get('created', '?')[:19].replace('T', ' '):<20} "
                             f"{str(e.get('shape', '?')):<15}")

        lines.append("=" * 80)
        self._show_text_window("Master-Bibliothek", "\n".join(lines))

    # ==================== BILDBEARBEITUNG ====================

    def _open_toolbox(self):
        """Öffnet den Astro-Werkzeugkasten (mit Fallback auf die klassische Nachbearbeitung)"""
        if hasattr(self, '_toolbox') and self._toolbox is not None:
            try:
                if self._toolbox.winfo_exists():
                    self._toolbox.lift()
                    self._toolbox.focus()
                    return
            except Exception:
                pass

        def result_getter():
            if self.last_processor is not None:
                return self.last_processor.result
            return None

        try:
            from gui.astro_toolbox import AstroToolboxWindow
            self._toolbox = AstroToolboxWindow(
                self.root,
                result_getter=result_getter,
                status_callback=self.status_var.set,
            )
        except ImportError:
            self._open_visual_postprocessing()

    def _open_visual_postprocessing(self):
        """Öffnet das klassische Fenster fuer visuelle Bildnachbearbeitung (Fallback)"""
        if hasattr(self, '_pp_window') and self._pp_window is not None:
            try:
                if self._pp_window.window.winfo_exists():
                    self._pp_window.window.lift()
                    self._pp_window.window.focus()
                    return
            except Exception:
                pass

        from gui.postprocessing_window import PostProcessingWindow

        def result_getter():
            if self.last_processor is not None:
                return self.last_processor.result
            return None

        self._pp_window = PostProcessingWindow(self.root, result_getter=result_getter)

    def _open_help(self, topic: str = "schnellstart"):
        """Oeffnet den Hilfebereich (ein Dialog pro Fenster)."""
        dlg = getattr(self, "_help_dialog", None)
        if dlg is not None:
            try:
                dlg.window.lift()
                dlg.window.focus()
                dlg._select_topic(topic)
                return
            except Exception:
                self._help_dialog = None
        try:
            from gui.help_dialog import HelpDialog
            self._help_dialog = HelpDialog(self.root, initial_topic=topic)
        except Exception as e:
            messagebox.showerror("Fehler", f"Hilfe konnte nicht geoeffnet werden:\n{e}")

    def _show_help(self):
        """Zeigt den Hilfebereich (Schnellstart)"""
        self._open_help("schnellstart")

    def _show_about(self):
        """Zeigt den Ueber-Dialog (Hilfebereich, Thema Ueber & Lizenzen)"""
        self._open_help("ueber")


def run_gui():
    """Startet die GUI"""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")

    root = ctk.CTk()
    app = MainWindow(root)
    root.mainloop()
