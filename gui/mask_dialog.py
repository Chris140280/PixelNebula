"""
Maskendialog fuer die selektive Farbbearbeitung der Astro-Toolbox.
Drei Masken-Quellen: automatische Stern-Erkennung, Helligkeits-
Schwellwert und manuelle Auswahl (Pinsel/Rechteck) auf der Vorschau.
Die Maske wird als rotes Overlay angezeigt.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk

import numpy as np
import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from core.astro_tools import AstroTools

DISPLAY_MAX = 640   # max. Kantenlaenge der Anzeige im Dialog (px)


class MaskDialog:
    """Dialog zum Konfigurieren und Malen selektiver Masken.

    px-Angaben (Stern-Radius, Pinselgroesse, Weichzeichner) beziehen sich
    auf das Vollbild und werden fuer die Vorschau herunter skaliert.
    """

    def __init__(self, master, toolbox):
        self.toolbox = toolbox
        self.window = ctk.CTkToplevel(master)
        self.window.title("PixelNebula — Selektive Masken")
        self.window.geometry("1180x760")
        self.window.minsize(940, 620)

        src = getattr(toolbox, "preview_source", None)
        if src is None:
            self.window.destroy()
            raise ValueError("Kein Bild geladen")

        base = np.asarray(src, dtype=np.float32)
        if base.ndim == 3 and base.shape[2] > 3:
            base = base[:, :, :3]
        elif base.ndim == 3 and base.shape[2] not in (3,):
            base = base.mean(axis=2, dtype=np.float32)
        self.base = np.clip(base, 0.0, 1.0)
        self.h, self.w = self.base.shape[:2]

        # px-Werte der Konfiguration beziehen sich auf das Vollbild
        working = getattr(toolbox, "working", None)
        self.full_w = working.shape[1] if working is not None else self.w
        self.px_scale = self.w / max(float(self.full_w), 1.0)

        # Anzeige-Aufloesung
        f = min(DISPLAY_MAX / max(self.w, self.h), 1.0)
        self.disp_w = max(1, int(round(self.w * f)))
        self.disp_h = max(1, int(round(self.h * f)))
        self.disp_scale = self.disp_w / float(self.w)

        # Konfiguration (Kopie) und manuelle Maske (Basis-Aufloesung)
        self.cfg = dict(getattr(toolbox, "mask_config", None) or {})
        for k, v in (("star_radius", 10.0), ("star_softness", 2.0),
                     ("bright_lo", 0.60), ("bright_hi", 0.90),
                     ("manual_soft", 2.0)):
            self.cfg.setdefault(k, v)
        um = getattr(toolbox, "user_mask", None)
        if um is not None:
            m = np.asarray(um, dtype=np.float32)
            if m.ndim == 3:
                m = m.mean(axis=2, dtype=np.float32)
            if m.shape != (self.h, self.w):
                m = cv2.resize(m, (self.w, self.h),
                               interpolation=cv2.INTER_LINEAR)
            self.manual = np.clip(m, 0.0, 1.0).astype(np.float32)
        else:
            self.manual = np.zeros((self.h, self.w), dtype=np.float32)

        self.mask = np.zeros((self.h, self.w), dtype=np.float32)
        self._photo = None
        self._recompute_job = None
        self._drawing = False
        self._rect_start = None
        self._rect_current = None

        # Tk-Variablen (nur Main-Thread)
        self.source_var = tk.StringVar(value="Sterne")
        self.show_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value="Pinsel")
        self.star_radius_var = tk.DoubleVar(value=float(self.cfg["star_radius"]))
        self.star_soft_var = tk.DoubleVar(value=float(self.cfg["star_softness"]))
        self.bright_lo_var = tk.DoubleVar(value=float(self.cfg["bright_lo"]))
        self.bright_hi_var = tk.DoubleVar(value=float(self.cfg["bright_hi"]))
        self.brush_var = tk.DoubleVar(value=20.0)
        self.soft_var = tk.DoubleVar(value=float(self.cfg["manual_soft"]))
        self.coverage_var = tk.StringVar(value="")

        self._build_ui()
        self._recompute_mask()
        self.window.protocol("WM_DELETE_WINDOW", self._cancel)

    # ==================== UI ====================

    def _build_ui(self):
        self.window.grid_columnconfigure(0, weight=1)
        self.window.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(self.window, corner_radius=0, fg_color="#161616")
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        self.canvas = tk.Canvas(left, bg="#161616", highlightthickness=0,
                                borderwidth=0,
                                width=self.disp_w, height=self.disp_h)
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<Button-1>", self._on_down)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)
        ctk.CTkLabel(left, textvariable=self.coverage_var,
                     text_color="gray").pack(anchor="w", padx=14, pady=(0, 8))

        right = ctk.CTkFrame(self.window, width=340, corner_radius=0)
        right.grid(row=0, column=1, sticky="nsw", padx=(5, 10), pady=10)
        right.grid_propagate(False)

        ctk.CTkLabel(right, text="Masken-Quelle",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=14, pady=(14, 4))
        ctk.CTkOptionMenu(right, values=["Sterne", "Helligkeit", "Manuell"],
                          variable=self.source_var,
                          command=self._on_source).pack(fill="x", padx=14, pady=(0, 10))

        self.controls = ctk.CTkScrollableFrame(right, fg_color="transparent")
        self.controls.pack(fill="both", expand=True, padx=14)

        cb = ctk.CTkCheckBox(right, text="Maske als Overlay anzeigen",
                             variable=self.show_var,
                             command=self._refresh_view)
        cb.pack(anchor="w", padx=14, pady=(8, 4))
        if self.show_var.get():
            cb.select()

        btn_row = ctk.CTkFrame(right, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=14)
        ctk.CTkButton(btn_row, text="Abbrechen", width=120,
                      command=self._cancel).pack(side="left", padx=(0, 6))
        ctk.CTkButton(btn_row, text="Übernehmen", width=140,
                      command=self._accept,
                      fg_color="#2e7d4f", hover_color="#3a9160").pack(side="right")

        self._build_source_controls()

    def _add_slider(self, parent, label, var, minv, maxv,
                    fmt="{:.1f}", command=None):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=5)
        ctk.CTkLabel(row, text=label, anchor="w").pack(anchor="w")
        inner = ctk.CTkFrame(row, fg_color="transparent")
        inner.pack(fill="x")
        value_lbl = ctk.CTkLabel(inner, text="", width=60, anchor="e")
        value_lbl.pack(side="right")
        slider = ctk.CTkSlider(inner, from_=minv, to=maxv)
        slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        slider.set(var.get())

        def on_slide(v):
            var.set(float(v))
            value_lbl.configure(text=fmt.format(v))
            if command is not None:
                command()

        slider.configure(command=on_slide)
        value_lbl.configure(text=fmt.format(var.get()))
        return slider

    def _build_source_controls(self):
        for w in self.controls.winfo_children():
            w.destroy()
        src = self.source_var.get()

        if src == "Sterne":
            ctk.CTkLabel(self.controls,
                         text="Sterne werden automatisch erkannt.\n"
                              "Radien in Vollbild-Pixeln.",
                         text_color="gray", justify="left").pack(anchor="w", pady=(0, 6))
            self._add_slider(self.controls, "Stern-Radius (px)",
                             self.star_radius_var, 2, 60, "{:.0f}",
                             self._schedule_recompute)
            self._add_slider(self.controls, "Kern-Weichheit (px)",
                             self.star_soft_var, 0, 15, "{:.1f}",
                             self._schedule_recompute)
            ctk.CTkButton(self.controls, text="Neu erkennen", height=28,
                          command=self._recompute_mask).pack(anchor="w", pady=8)

        elif src == "Helligkeit":
            ctk.CTkLabel(self.controls,
                         text="Auswahl nach Helligkeit (Luminanz 0..1):\n"
                              "unterhalb der Untergrenze = 0,\n"
                              "oberhalb der Obergrenze = 1.",
                         text_color="gray", justify="left").pack(anchor="w", pady=(0, 6))
            self._add_slider(self.controls, "Untergrenze",
                             self.bright_lo_var, 0.0, 1.0, "{:.2f}",
                             self._schedule_recompute)
            self._add_slider(self.controls, "Obergrenze",
                             self.bright_hi_var, 0.0, 1.0, "{:.2f}",
                             self._schedule_recompute)

        else:  # Manuell
            ctk.CTkLabel(self.controls,
                         text="Auf das Bild malen, um Bereiche zu\n"
                              "markieren (Pinsel oder Rechteck).",
                         text_color="gray", justify="left").pack(anchor="w", pady=(0, 6))
            row = ctk.CTkFrame(self.controls, fg_color="transparent")
            row.pack(fill="x", pady=4)
            ctk.CTkRadioButton(row, text="Pinsel", variable=self.mode_var,
                               value="Pinsel").pack(side="left", padx=(0, 10))
            ctk.CTkRadioButton(row, text="Rechteck", variable=self.mode_var,
                               value="Rechteck").pack(side="left")
            self._add_slider(self.controls, "Pinselgröße (px, Vollbild)",
                             self.brush_var, 2, 200, "{:.0f}")
            self._add_slider(self.controls, "Weichzeichnen (px, Vollbild)",
                             self.soft_var, 0, 30, "{:.1f}",
                             self._schedule_recompute)
            row2 = ctk.CTkFrame(self.controls, fg_color="transparent")
            row2.pack(fill="x", pady=8)
            ctk.CTkButton(row2, text="Alles löschen", width=110, height=28,
                          command=self._clear_manual).pack(side="left", padx=(0, 6))
            ctk.CTkButton(row2, text="Invertieren", width=110, height=28,
                          command=self._invert_manual).pack(side="left")

    def _on_source(self, choice):
        self._rect_start = None
        self._rect_current = None
        self._build_source_controls()
        self._recompute_mask()

    # ==================== Maskenberechnung ====================

    def _schedule_recompute(self):
        if self._recompute_job is not None:
            try:
                self.window.after_cancel(self._recompute_job)
            except Exception:
                pass
        self._recompute_job = self.window.after(250, self._recompute_mask)

    def _recompute_mask(self):
        self._recompute_job = None
        src = self.source_var.get()
        try:
            if src == "Sterne":
                r_full = float(self.star_radius_var.get())
                s_full = float(self.star_soft_var.get())
                self.cfg["star_radius"] = r_full
                self.cfg["star_softness"] = s_full
                self.mask = AstroTools.star_mask(
                    self.base,
                    radius=max(1.0, r_full * self.px_scale),
                    softness=max(0.0, s_full * self.px_scale))
            elif src == "Helligkeit":
                lo = float(self.bright_lo_var.get())
                hi = float(self.bright_hi_var.get())
                self.cfg["bright_lo"] = lo
                self.cfg["bright_hi"] = hi
                self.mask = AstroTools.brightness_mask(self.base, lo=lo, hi=hi)
            else:
                soft_full = float(self.soft_var.get())
                self.cfg["manual_soft"] = soft_full
                m = self.manual
                soft = soft_full * self.px_scale
                if soft > 0.0:
                    m = cv2.GaussianBlur(m, (0, 0), sigmaX=soft, sigmaY=soft)
                self.mask = np.clip(m, 0.0, 1.0).astype(np.float32)
        except Exception:
            self.mask = np.zeros((self.h, self.w), dtype=np.float32)
        self._refresh_view()

    # ==================== Anzeige ====================

    def _refresh_view(self):
        rgb = (self.base if self.base.ndim == 3
               else np.stack([self.base] * 3, axis=2))
        disp = cv2.resize(rgb, (self.disp_w, self.disp_h),
                          interpolation=cv2.INTER_AREA)
        m = self.mask
        if m.shape != (self.disp_h, self.disp_w):
            m = cv2.resize(m, (self.disp_w, self.disp_h),
                           interpolation=cv2.INTER_LINEAR)
        if self.show_var.get() and float(m.max()) > 0.0:
            a = (0.55 * m)[:, :, None].astype(np.float32)
            red = np.array([1.0, 0.15, 0.2], dtype=np.float32)
            disp = disp * (1.0 - a) + red[None, None, :] * a
        img8 = (np.clip(disp, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        self._photo = ImageTk.PhotoImage(Image.fromarray(img8, "RGB"))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        if self._rect_start is not None and self._rect_current is not None:
            self.canvas.create_rectangle(
                self._rect_start[0] * self.disp_scale,
                self._rect_start[1] * self.disp_scale,
                self._rect_current[0] * self.disp_scale,
                self._rect_current[1] * self.disp_scale,
                outline="#ff5050", width=2)
        share = float((self.mask > 0.5).mean()) * 100.0
        self.coverage_var.set(f"Maskenanteil: {share:.1f} % der Bildfläche")

    # ==================== Manuelles Malen ====================

    def _to_base(self, event):
        x = int(round(event.x / max(self.disp_scale, 1e-6)))
        y = int(round(event.y / max(self.disp_scale, 1e-6)))
        return (int(np.clip(x, 0, self.w - 1)),
                int(np.clip(y, 0, self.h - 1)))

    def _on_down(self, event):
        if self.source_var.get() != "Manuell":
            return
        self._drawing = True
        x, y = self._to_base(event)
        if self.mode_var.get() == "Rechteck":
            self._rect_start = (x, y)
            self._rect_current = (x, y)
            self._refresh_view()
        else:
            self._paint_brush(x, y)

    def _on_drag(self, event):
        if not self._drawing or self.source_var.get() != "Manuell":
            return
        x, y = self._to_base(event)
        if self.mode_var.get() == "Rechteck" and self._rect_start is not None:
            self._rect_current = (x, y)
            self._refresh_view()
        else:
            self._paint_brush(x, y)

    def _on_up(self, event):
        if not self._drawing:
            return
        self._drawing = False
        if self.source_var.get() != "Manuell":
            return
        x, y = self._to_base(event)
        if self.mode_var.get() == "Rechteck" and self._rect_start is not None:
            x0, y0 = self._rect_start
            xa, xb = sorted((x0, x))
            ya, yb = sorted((y0, y))
            self.manual[ya:yb + 1, xa:xb + 1] = 1.0
            self._rect_start = None
            self._rect_current = None
        else:
            self._paint_brush(x, y)
        self._recompute_mask()

    def _paint_brush(self, x, y):
        r = max(1, int(round(float(self.brush_var.get()) * 0.5 * self.px_scale)))
        cv2.circle(self.manual, (x, y), r, 1.0, -1)
        self._recompute_mask()

    def _clear_manual(self):
        self.manual[:] = 0.0
        self._recompute_mask()

    def _invert_manual(self):
        self.manual = 1.0 - self.manual
        self._recompute_mask()

    # ==================== Übernehmen / Schließen ====================

    def _accept(self):
        self.cfg["star_radius"] = float(self.star_radius_var.get())
        self.cfg["star_softness"] = float(self.star_soft_var.get())
        self.cfg["bright_lo"] = float(self.bright_lo_var.get())
        self.cfg["bright_hi"] = float(self.bright_hi_var.get())
        self.cfg["manual_soft"] = float(self.soft_var.get())
        tb = self.toolbox
        if hasattr(tb, "mask_config"):
            tb.mask_config.update(self.cfg)
        else:
            tb.mask_config = dict(self.cfg)
        # Manuelle Maske in Vollbild-Aufloesung speichern, damit sie beim
        # Bake nicht blockig von der Preview-Aufloesung hochskaliert wird
        manual = self.manual
        working = getattr(tb, "working", None)
        if working is not None and tuple(manual.shape) != tuple(working.shape[:2]):
            manual = cv2.resize(manual, (working.shape[1], working.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
        tb.user_mask = (manual.copy() if float(manual.max()) > 0.0 else None)
        try:
            tb._schedule_preview()
        except Exception:
            pass
        self._close()

    def _cancel(self):
        self._close()

    def _close(self):
        if self._recompute_job is not None:
            try:
                self.window.after_cancel(self._recompute_job)
            except Exception:
                pass
            self._recompute_job = None
        try:
            self.toolbox._mask_dialog = None
        except Exception:
            pass
        try:
            self.window.destroy()
        except Exception:
            pass
