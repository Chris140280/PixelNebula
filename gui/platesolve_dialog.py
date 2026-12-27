"""
Plate-Solve-Dialog (CustomTkinter)

GUI fuer Plate Solving mit Positions-Hinweis gegen einen lokalen
Gaia-DR3-Katalog: Katalog-Verwaltung (Download via ESA-TAP) und
Loesung mit WCS-Uebernahme fuer den FITS-Export der Toolbox.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk


def current_epoch() -> float:
    """Aktuelles Datum als Dezimaljahr (fuer Eigenbewegungs-Propagation)."""
    now = datetime.now()
    start = datetime(now.year, 1, 1)
    end = datetime(now.year + 1, 1, 1)
    return now.year + (now - start).total_seconds() / (end - start).total_seconds()


def parse_ra(text: str) -> float:
    """RA als Dezimalgrad oder sexagesimal (3:47:12, 3h47m12s) -> Grad."""
    t = text.strip().lower()
    for ch in ("h", "m", "s"):
        t = t.replace(ch, ":" if ch != "s" else "")
    if ":" in t:
        parts = [p for p in t.split(":") if p.strip() != ""]
        vals = [float(p) for p in parts]
        while len(vals) < 3:
            vals.append(0.0)
        return (vals[0] * 15.0 + vals[1] * 15.0 / 60.0
                + vals[2] * 15.0 / 3600.0) % 360.0
    return float(t) % 360.0


def parse_dec(text: str) -> float:
    """Dec als Dezimalgrad oder sexagesimal (+24:07:30) -> Grad."""
    t = text.strip().lower().replace("d", ":").replace("°", ":")
    for ch in ("m", "s"):
        t = t.replace(ch, ":" if ch != "s" else "")
    sign = 1.0
    if t.startswith("-"):
        sign = -1.0
        t = t[1:]
    elif t.startswith("+"):
        t = t[1:]
    if ":" in t:
        parts = [p for p in t.split(":") if p.strip() != ""]
        vals = [float(p) for p in parts]
        while len(vals) < 3:
            vals.append(0.0)
        return sign * (vals[0] + vals[1] / 60.0 + vals[2] / 3600.0)
    return sign * float(t)


class PlateSolveDialog:
    """Dialog fuer Plate Solving mit Positions-Hinweis (WCS via Gaia)."""

    def __init__(self, master, toolbox):
        self.toolbox = toolbox
        self.window = ctk.CTkToplevel(master)
        self.window.title("PixelNebula — Plate Solving (Astrometrie)")
        self.window.geometry("780x880")
        self.window.minsize(640, 640)

        self.catalog = getattr(toolbox, "_gaia_catalog", None)
        self._pending_result = None
        self._busy = False
        self._queue: queue.Queue = queue.Queue()
        self._poll_id: Optional[str] = None

        self._build_ui()

        # Vorbelegung aus der Toolbox
        path = getattr(toolbox, "_gaia_catalog_path", "")
        if path:
            self.catalog_path_var.set(path)
        if self.catalog is not None:
            self._update_catalog_info()
        self.epoch_var.set(f"{current_epoch():.2f}")

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_id = self.window.after(100, self._poll)

    # ==================== UI ====================

    def _build_ui(self):
        main = ctk.CTkScrollableFrame(self.window, corner_radius=0,
                                      fg_color="transparent")
        main.pack(fill="both", expand=True, padx=10, pady=10)

        # ---------- Katalog ----------
        cat_frame = ctk.CTkFrame(main)
        cat_frame.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(cat_frame, text="Gaia-Katalog (lokal)",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 6))

        row = ctk.CTkFrame(cat_frame, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=2)
        self.catalog_path_var = tk.StringVar(value="")
        ctk.CTkEntry(row, textvariable=self.catalog_path_var,
                     placeholder_text="Pfad zur Katalogdatei (.npz)").pack(
            side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(row, text="...", width=36,
                      command=self._on_browse_catalog).pack(side="left", padx=2)
        ctk.CTkButton(row, text="Laden", width=70,
                      command=self._on_load_catalog).pack(side="left", padx=2)

        self.catalog_info_var = tk.StringVar(value="Kein Katalog geladen.")
        ctk.CTkLabel(cat_frame, textvariable=self.catalog_info_var,
                     text_color="gray", justify="left", anchor="w").pack(
            anchor="w", padx=12, pady=(4, 6))

        self.builder_visible = tk.BooleanVar(value=False)
        btn_row = ctk.CTkFrame(cat_frame, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 10))
        ctk.CTkButton(btn_row, text="Katalog erstellen (Download) ...",
                      height=28, command=self._toggle_builder).pack(
            side="left", padx=(0, 6))
        ctk.CTkButton(btn_row, text="Aus XML importieren ...",
                      height=28, command=self._on_import_xml).pack(side="left")

        # ---------- Katalog-Builder ----------
        self.builder_frame = ctk.CTkFrame(cat_frame, fg_color=("#2b2b2b", "#242424"))
        self.builder_frame.pack(fill="x", padx=12, pady=(0, 10))
        self.builder_frame.pack_forget()

        def add_row(parent, label, var, width=140):
            r = ctk.CTkFrame(parent, fg_color="transparent")
            r.pack(fill="x", pady=2)
            ctk.CTkLabel(r, text=label, width=150, anchor="w").pack(side="left")
            ctk.CTkEntry(r, textvariable=var, width=width).pack(side="left")
            return r

        self.build_mag_var = tk.StringVar(value="15.0")
        add_row(self.builder_frame, "Magnitudenlimit (G <)", self.build_mag_var)
        self.build_region_var = tk.StringVar(value="Gesamter Himmel")
        r = ctk.CTkFrame(self.builder_frame, fg_color="transparent")
        r.pack(fill="x", pady=2)
        ctk.CTkLabel(r, text="Region", width=150, anchor="w").pack(side="left")
        ctk.CTkOptionMenu(r, variable=self.build_region_var,
                          values=["Gesamter Himmel", "Kegel um RA/Dec"],
                          width=180).pack(side="left")
        self.build_ra_var = tk.StringVar(value="")
        add_row(self.builder_frame, "Kegel RA (Grad/h:m:s)", self.build_ra_var)
        self.build_dec_var = tk.StringVar(value="")
        add_row(self.builder_frame, "Kegel Dec", self.build_dec_var)
        self.build_radius_var = tk.StringVar(value="5.0")
        add_row(self.builder_frame, "Kegel Radius (Grad)", self.build_radius_var)
        self.build_path_var = tk.StringVar(value="")
        r = ctk.CTkFrame(self.builder_frame, fg_color="transparent")
        r.pack(fill="x", pady=2)
        ctk.CTkLabel(r, text="Zieldatei (.npz)", width=150, anchor="w").pack(side="left")
        ctk.CTkEntry(r, textvariable=self.build_path_var).pack(
            side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(r, text="...", width=36,
                      command=self._on_browse_build_path).pack(side="left")

        r = ctk.CTkFrame(self.builder_frame, fg_color="transparent")
        r.pack(fill="x", pady=(6, 2))
        ctk.CTkButton(r, text="Download starten", height=28,
                      command=self._on_start_build).pack(side="left")
        self.build_progress = ctk.CTkProgressBar(r, height=10)
        self.build_progress.pack(side="left", fill="x", expand=True, padx=10)
        self.build_progress.set(0.0)
        self.build_status_var = tk.StringVar(value="")
        ctk.CTkLabel(self.builder_frame, textvariable=self.build_status_var,
                     text_color="gray", anchor="w", justify="left").pack(
            anchor="w", pady=(2, 2))
        self.build_log = ctk.CTkTextbox(self.builder_frame, height=90,
                                        state="disabled")
        self.build_log.pack(fill="x", pady=(2, 10))

        # ---------- Loesung ----------
        solve_frame = ctk.CTkFrame(main)
        solve_frame.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(solve_frame, text="Lösung (Positions-Hinweis)",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=12, pady=(10, 6))

        img = getattr(self.toolbox, "working", None)
        if img is not None:
            h, w = img.shape[:2]
            img_txt = f"Bild: {w}x{h} px (aktuelles Toolbox-Bild)"
        else:
            img_txt = "Kein Bild in der Toolbox geladen!"
        self.image_info_var = tk.StringVar(value=img_txt)
        ctk.CTkLabel(solve_frame, textvariable=self.image_info_var,
                     text_color="gray").pack(anchor="w", padx=12, pady=(0, 6))

        def add_solve_row(label, var, hint=""):
            r = ctk.CTkFrame(solve_frame, fg_color="transparent")
            r.pack(fill="x", padx=12, pady=2)
            ctk.CTkLabel(r, text=label, width=170, anchor="w").pack(side="left")
            ctk.CTkEntry(r, textvariable=var, width=160).pack(side="left")
            if hint:
                ctk.CTkLabel(r, text=hint, text_color="gray").pack(
                    side="left", padx=8)

        self.ra_var = tk.StringVar(value="")
        add_solve_row("RA Zentrum", self.ra_var, "z. B. 56.75 oder 3:47:00")
        self.dec_var = tk.StringVar(value="")
        add_solve_row("Dec Zentrum", self.dec_var, "z. B. +24.12 oder +24:07:12")
        self.scale_var = tk.StringVar(value="")
        add_solve_row("Bildmaßstab (\"/px)", self.scale_var, "z. B. 2.5")
        self.rot_var = tk.StringVar(value="0")
        add_solve_row("Rotation (PA, Grad)", self.rot_var, "0 = Norden oben")
        self.epoch_var = tk.StringVar(value="")
        add_solve_row("Epoche (Jahr)", self.epoch_var, "fuer Eigenbewegung")
        self.search_var = tk.StringVar(value="")
        add_solve_row("Suchradius (px)", self.search_var, "leer = automatisch")

        r = ctk.CTkFrame(solve_frame, fg_color="transparent")
        r.pack(fill="x", padx=12, pady=(8, 4))
        ctk.CTkButton(r, text="Lösen", height=32, width=110,
                      fg_color="#1f6aa5", hover_color="#2a7ab5",
                      command=self._on_solve).pack(side="left")
        self.solve_progress = ctk.CTkProgressBar(r, height=10)
        self.solve_progress.pack(side="left", fill="x", expand=True, padx=10)
        self.solve_progress.set(0.0)
        self.solve_status_var = tk.StringVar(value="")
        ctk.CTkLabel(solve_frame, textvariable=self.solve_status_var,
                     text_color="gray", anchor="w", justify="left").pack(
            anchor="w", padx=12, pady=(0, 4))

        self.result_box = ctk.CTkTextbox(solve_frame, height=130,
                                         state="disabled")
        self.result_box.pack(fill="x", padx=12, pady=(4, 6))

        self.wcs_button = ctk.CTkButton(
            solve_frame, text="WCS für FITS-Export übernehmen", height=30,
            fg_color="#2e7d4f", hover_color="#3a9160",
            command=self._on_take_wcs, state="disabled")
        self.wcs_button.pack(anchor="w", padx=12, pady=(0, 12))

    # ==================== Katalog ====================

    def _toggle_builder(self):
        self.builder_visible.set(not self.builder_visible.get())
        if self.builder_visible.get():
            # builder_frame ist das letzte Kind -> pack haengt es ans Ende
            self.builder_frame.pack(fill="x", padx=12, pady=(0, 10))
        else:
            self.builder_frame.pack_forget()

    def _on_browse_catalog(self):
        path = filedialog.askopenfilename(
            title="Gaia-Katalog wählen",
            filetypes=[("Gaia-Katalog", "*.npz"), ("Alle Dateien", "*.*")])
        if path:
            self.catalog_path_var.set(path)

    def _on_browse_build_path(self):
        path = filedialog.asksaveasfilename(
            title="Katalog speichern als", defaultextension=".npz",
            filetypes=[("Gaia-Katalog", "*.npz")])
        if path:
            self.build_path_var.set(path)

    def _on_import_xml(self):
        """Importiert einen Gaia-Katalog aus XML/VOTable in das .npz-Format."""
        if self._busy:
            return
        xml_path = filedialog.askopenfilename(
            title="Gaia-Katalog als XML/VOTable waehlen",
            filetypes=[("VOTable / XML", "*.xml *.votable *.vot"),
                       ("Alle Dateien", "*.*")])
        if not xml_path:
            return
        out_path = filedialog.asksaveasfilename(
            title="Importierten Katalog speichern als",
            defaultextension=".npz",
            filetypes=[("Gaia-Katalog", "*.npz")])
        if not out_path:
            return
        # Builder-Frame fuer Fortschritt/Log sichtbar machen
        if not self.builder_visible.get():
            self._toggle_builder()
        self._busy = True
        self.build_progress.set(0.0)
        self.build_status_var.set("Import laeuft ...")
        self._log_clear()

        def work():
            try:
                from core.catalog import GaiaCatalog
                GaiaCatalog.import_votable(
                    xml_path, out_path,
                    progress_cb=lambda f, m: self._queue.put(("cat_progress", f, m)),
                    log_cb=lambda m: self._queue.put(("cat_log", m)))
                self._queue.put(("cat_done", out_path, None))
            except Exception as e:
                self._queue.put(("cat_done", out_path, str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _on_load_catalog(self):
        path = self.catalog_path_var.get().strip()
        if not path:
            self._on_browse_catalog()
            path = self.catalog_path_var.get().strip()
            if not path:
                return
        try:
            self._load_catalog(path)
        except Exception as e:
            messagebox.showerror("Fehler", f"Katalog konnte nicht geladen werden:\n{e}")

    def _load_catalog(self, path: str):
        from core.catalog import GaiaCatalog
        self.catalog = GaiaCatalog(path)
        self.toolbox._gaia_catalog = self.catalog
        self.toolbox._gaia_catalog_path = path
        self._update_catalog_info()

    def _update_catalog_info(self):
        if self.catalog is None:
            self.catalog_info_var.set("Kein Katalog geladen.")
            return
        info = self.catalog.info()
        mag = info.get("mag_limit")
        mag_txt = f"G<{mag}" if mag is not None else "Limit unbekannt"
        self.catalog_info_var.set(
            f"{info['count']:,} Sterne | {mag_txt} | Region: {info.get('region', '?')}\n"
            f"Datei: {Path(info['path']).name}")

    def _on_start_build(self):
        if self._busy:
            return
        try:
            mag = float(self.build_mag_var.get())
        except ValueError:
            messagebox.showerror("Eingabefehler", "Magnitudenlimit muss eine Zahl sein.")
            return
        region = self.build_region_var.get()
        cone = None
        if region.startswith("Kegel"):
            try:
                cone = (parse_ra(self.build_ra_var.get()),
                        parse_dec(self.build_dec_var.get()),
                        float(self.build_radius_var.get()))
            except ValueError:
                messagebox.showerror("Eingabefehler",
                                     "Kegel RA/Dec/Radius ungültig.")
                return
            if cone[2] <= 0:
                messagebox.showerror("Eingabefehler", "Radius muss > 0 sein.")
                return
        elif mag >= 14.0:
            if not messagebox.askyesno(
                    "Großer Download",
                    f"Gesamthimmel mit G<{mag} umfasst Millionen von Sternen "
                    f"(Dateigröße grob ab ~0.5 GB) und der Download dauert "
                    f"lange. Fortfahren?"):
                return

        path = self.build_path_var.get().strip()
        if not path:
            self._on_browse_build_path()
            path = self.build_path_var.get().strip()
            if not path:
                return

        self._busy = True
        self.build_progress.set(0.0)
        self.build_status_var.set("Download läuft ...")
        self._log_clear()

        def work():
            try:
                from core.catalog import GaiaCatalog
                GaiaCatalog.build(
                    path, mag_limit=mag, cone=cone,
                    progress_cb=lambda f, m: self._queue.put(("cat_progress", f, m)),
                    log_cb=lambda m: self._queue.put(("cat_log", m)))
                self._queue.put(("cat_done", path, None))
            except Exception as e:
                self._queue.put(("cat_done", path, str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _log_clear(self):
        self.build_log.configure(state="normal")
        self.build_log.delete("1.0", "end")
        self.build_log.configure(state="disabled")

    def _log_append(self, msg: str):
        self.build_log.configure(state="normal")
        self.build_log.insert("end", msg + "\n")
        self.build_log.see("end")
        self.build_log.configure(state="disabled")

    # ==================== Loesung ====================

    def _on_solve(self):
        if self._busy:
            return
        img = getattr(self.toolbox, "working", None)
        if img is None:
            messagebox.showinfo("Kein Bild",
                                "Bitte zuerst in der Toolbox ein Bild laden.")
            return
        if self.catalog is None:
            path = self.catalog_path_var.get().strip()
            if not path:
                messagebox.showinfo("Kein Katalog",
                                    "Bitte zuerst einen Gaia-Katalog laden "
                                    "oder erstellen.")
                return
            try:
                self._load_catalog(path)
            except Exception as e:
                messagebox.showerror("Fehler",
                                     f"Katalog konnte nicht geladen werden:\n{e}")
                return
        try:
            ra = parse_ra(self.ra_var.get())
            dec = parse_dec(self.dec_var.get())
            scale = float(self.scale_var.get())
            rot = float(self.rot_var.get() or 0.0)
            epoch = float(self.epoch_var.get())
            sr = self.search_var.get().strip()
            search_px = float(sr) if sr else None
        except ValueError:
            messagebox.showerror(
                "Eingabefehler",
                "RA, Dec, Maßstab, Rotation und Epoche müssen Zahlen sein.\n"
                "RA z. B. 56.75 oder 3:47:00 — Dec z. B. +24.12 oder +24:07:12.")
            return
        if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0 and scale > 0.0):
            messagebox.showerror("Eingabefehler",
                                 "Ungültige Werte (RA 0..360, Dec -90..90, "
                                 "Maßstab > 0).")
            return

        self._busy = True
        self._pending_result = None
        self.wcs_button.configure(state="disabled")
        self.solve_progress.set(0.0)
        self.solve_status_var.set("Löse ...")
        self._set_result_text("")

        def work():
            try:
                from core.platesolver import solve
                res = solve(
                    img, self.catalog, ra, dec, scale,
                    rotation_hint_deg=rot, epoch=epoch,
                    search_radius_px=search_px,
                    progress_cb=lambda f, m: self._queue.put(
                        ("solve_progress", f, m)))
                self._queue.put(("solve_done", res))
            except Exception as e:
                self._queue.put(("solve_error", str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _on_take_wcs(self):
        res = self._pending_result
        if res is None or not res.success or res.wcs is None:
            return
        self.toolbox.wcs_solution = res
        try:
            self.toolbox.status_callback(
                "WCS übernommen — wird beim FITS-Speichern mitgeschrieben.")
        except Exception:
            pass
        self.solve_status_var.set(
            "WCS übernommen — beim FITS-Speichern in der Toolbox "
            "wird er in den Header geschrieben.")

    def _set_result_text(self, text: str):
        self.result_box.configure(state="normal")
        self.result_box.delete("1.0", "end")
        if text:
            self.result_box.insert("1.0", text)
        self.result_box.configure(state="disabled")

    # ==================== Queue-Polling ====================

    def _poll(self):
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]
                if kind == "cat_progress":
                    self.build_progress.set(float(msg[1]))
                    self.build_status_var.set(str(msg[2]))
                elif kind == "cat_log":
                    self._log_append(str(msg[1]))
                elif kind == "cat_done":
                    self._busy = False
                    path, err = msg[1], msg[2]
                    if err:
                        self.build_status_var.set(f"Fehler: {err}")
                        messagebox.showerror("Download fehlgeschlagen", err)
                    else:
                        self.build_status_var.set("Katalog fertig.")
                        self.catalog_path_var.set(path)
                        try:
                            self._load_catalog(path)
                        except Exception as e:
                            messagebox.showerror(
                                "Fehler", f"Katalog laden fehlgeschlagen:\n{e}")
                elif kind == "solve_progress":
                    self.solve_progress.set(float(msg[1]))
                    self.solve_status_var.set(str(msg[2]))
                elif kind == "solve_done":
                    self._busy = False
                    res = msg[1]
                    self._pending_result = res
                    self._set_result_text(res.summary())
                    if res.success:
                        self.solve_status_var.set("Lösung gefunden.")
                        self.wcs_button.configure(state="normal")
                    else:
                        self.solve_status_var.set("Lösung fehlgeschlagen.")
                elif kind == "solve_error":
                    self._busy = False
                    self.solve_status_var.set(f"Fehler: {msg[1]}")
                    self._set_result_text(f"Fehler:\n{msg[1]}")
        except queue.Empty:
            pass
        except Exception:
            return  # Fenster inzwischen zerstoert
        try:
            self._poll_id = self.window.after(100, self._poll)
        except Exception:
            pass

    def _on_close(self):
        if self._poll_id is not None:
            try:
                self.window.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None
        if getattr(self.toolbox, "_ps_dialog", None) is self:
            self.toolbox._ps_dialog = None
        self.window.destroy()
