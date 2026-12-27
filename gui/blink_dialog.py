"""
Blink-Comparator fuer PixelNebula.

Blaettert durch die Light Frames (Pfeiltasten / Buttons), zeigt jedes
Bild gross an und erlaubt das manuelle Ausschliessen schlechter Frames
(Wolken, Flugzeugspuren, Nachfuehrfehler). Ausgeschlossene Frames werden
beim Stacking uebersprungen und im Projekt gespeichert.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk
from pathlib import Path
from typing import Callable, List, Optional, Set

import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk

PREVIEW_MAX = 1000  # maximale Kantenlaenge der Anzeige in px


class BlinkDialog:
    """Modaler Blink-Dialog ueber einer Liste von Bilddateien."""

    def __init__(self, master, files: List[str],
                 excluded: Optional[Set[str]] = None,
                 on_change: Optional[Callable[[Set[str]], None]] = None):
        self.files = list(files)
        self.excluded: Set[str] = set(excluded or set())
        self.on_change = on_change
        self.index = 0
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._cache: dict = {}  # path -> (PIL.Image, info)

        self.window = ctk.CTkToplevel(master)
        self.window.title("Blink-Comparator — Frames sichten")
        self.window.geometry("1100x820")
        self.window.minsize(700, 500)
        self.window.transient(master)
        self.window.grab_set()

        self._build_ui()
        self._show_current()

        self.window.bind("<Left>", lambda e: self._step(-1))
        self.window.bind("<Right>", lambda e: self._step(1))
        self.window.bind("<space>", lambda e: self._toggle_exclude())
        self.window.bind("x", lambda e: self._toggle_exclude())
        self.window.bind("<Escape>", lambda e: self.window.destroy())
        self.window.protocol("WM_DELETE_WINDOW", self.window.destroy)

    # ==================== UI ====================

    def _build_ui(self):
        top = ctk.CTkFrame(self.window, corner_radius=0)
        top.pack(fill="x")
        self.title_var = tk.StringVar(value="")
        ctk.CTkLabel(top, textvariable=self.title_var,
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            side="left", padx=14, pady=10)
        self.info_var = tk.StringVar(value="")
        ctk.CTkLabel(top, textvariable=self.info_var, text_color="gray").pack(
            side="right", padx=14)

        self.image_label = tk.Label(self.window, bg="#101010", borderwidth=0,
                                    highlightthickness=0)
        self.image_label.pack(fill="both", expand=True, padx=10, pady=10)

        bottom = ctk.CTkFrame(self.window, corner_radius=0)
        bottom.pack(fill="x")
        ctk.CTkButton(bottom, text="◀ Zurück", width=110,
                      command=lambda: self._step(-1)).pack(side="left", padx=8, pady=10)
        ctk.CTkButton(bottom, text="Weiter ▶", width=110,
                      command=lambda: self._step(1)).pack(side="left", padx=8)
        self.exclude_button = ctk.CTkButton(
            bottom, text="", width=200, command=self._toggle_exclude,
            fg_color="#a53a3a", hover_color="#c04a4a")
        self.exclude_button.pack(side="left", padx=16)
        self.counter_var = tk.StringVar(value="")
        ctk.CTkLabel(bottom, textvariable=self.counter_var).pack(side="left", padx=8)
        ctk.CTkButton(bottom, text="Schließen", width=100,
                      command=self.window.destroy).pack(side="right", padx=14)
        ctk.CTkLabel(
            bottom, text="Tasten: ←/→ blättern · Leertaste/x ausschließen · Esc schließen",
            text_color="gray").pack(side="right", padx=14)

    # ==================== Logik ====================

    def _step(self, delta: int):
        if not self.files:
            return
        self.index = (self.index + delta) % len(self.files)
        self._show_current()

    def _toggle_exclude(self):
        if not self.files:
            return
        path = self.files[self.index]
        if path in self.excluded:
            self.excluded.discard(path)
        else:
            self.excluded.add(path)
        if self.on_change:
            self.on_change(set(self.excluded))
        self._show_current()

    def _load(self, path: str):
        """Laedt ein Bild (gecacht) und skaliert es fuer die Anzeige."""
        if path in self._cache:
            return self._cache[path]
        from core.image_loader import ImageLoader
        arr, info = ImageLoader.load_image(path, preserve_color=True)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[..., :3]
        if arr.ndim == 3 and arr.shape[2] not in (1, 3):
            arr = arr.mean(axis=2)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        # Robust auf 0..1 stretch (p2/p99.8) fuer die Sichtung
        lo = float(np.percentile(arr, 2.0))
        hi = float(np.percentile(arr, 99.8))
        if hi > lo + 1e-12:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            arr = np.clip(arr, 0.0, 1.0)
        h, w = arr.shape[:2]
        m = max(h, w)
        if m > PREVIEW_MAX:
            import cv2
            f = PREVIEW_MAX / m
            arr = cv2.resize(arr, (max(1, int(w * f)), max(1, int(h * f))),
                             interpolation=cv2.INTER_AREA)
        if arr.ndim == 3:
            img8 = (arr * 255.0 + 0.5).astype(np.uint8)
            pil = Image.fromarray(img8, "RGB")
        else:
            img8 = (arr * 255.0 + 0.5).astype(np.uint8)
            pil = Image.fromarray(img8, "L")
        self._cache[path] = (pil, info)
        # Cache begrenzen (Speicher)
        if len(self._cache) > 12:
            oldest = next(iter(self._cache))
            if oldest != path:
                del self._cache[oldest]
        return self._cache[path]

    def _show_current(self):
        if not self.files:
            self.title_var.set("Keine Frames")
            return
        path = self.files[self.index]
        name = Path(path).name
        is_ex = path in self.excluded
        self.title_var.set(("[AUSGESCHLOSSEN] " if is_ex else "") + name)
        self.counter_var.set(f"{self.index + 1} / {len(self.files)}"
                             f"   ·   {len(self.excluded)} ausgeschlossen")
        self.exclude_button.configure(
            text="Wieder einschließen" if is_ex else "Frame ausschließen",
            fg_color="#2e7d4f" if is_ex else "#a53a3a",
            hover_color="#3a9160" if is_ex else "#c04a4a")
        try:
            pil, info = self._load(path)
            self._photo = ImageTk.PhotoImage(pil)
            self.image_label.configure(image=self._photo, text="")
            exp = info.get("exposure") or info.get("EXPTIME") or ""
            self.info_var.set(f"{pil.size[0]}x{pil.size[1]} px"
                              + (f"   ·   {exp} s" if exp else ""))
        except Exception as e:
            self.image_label.configure(image="", text=f"Fehler beim Laden:\n{e}",
                                       fg="#c66666")
            self.info_var.set("")
