"""
Dialog fuer die photometrische Farbkalibrierung (PCC) in der Toolbox.

Voraussetzung: Plate-Solve-Loesung (WCS) und ein Gaia-Katalog mit
BP-RP-Farbinformation (Format v2). Die Analyse läuft im Hintergrund-
Thread; das Ergebnis kann als eigene Ebene in die Werkzeugkette
uebernommen werden.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import queue
import threading
import tkinter as tk
from tkinter import messagebox
from typing import Optional

import customtkinter as ctk


class PccDialog:
    """PCC-Analyse-Dialog der Astro-Toolbox."""

    def __init__(self, master, toolbox):
        self.toolbox = toolbox
        self._queue: queue.Queue = queue.Queue()
        self._result: Optional[dict] = None
        self._running = False

        self.window = ctk.CTkToplevel(master)
        self.window.title("Photometrische Farbkalibrierung (PCC)")
        self.window.geometry("680x560")
        self.window.minsize(560, 460)
        self.window.transient(master)

        self._build_ui()
        self.window.after(100, self._poll)

    # ==================== UI ====================

    def _build_ui(self):
        info = ctk.CTkLabel(
            self.window, justify="left", anchor="w", wraplength=640, text=(
                "PCC kalibriert die Farbkanäle anhand echter Sternfarben:\n"
                "Sterne im Bild werden über die Plate-Solve-WCS dem Gaia-Katalog\n"
                "zugeordnet; aus ihren BP-RP-Farben werden RGB-Verstärkungen\n"
                "abgeleitet, sodass die Weissreferenz farbneutral erscheint.\n\n"
                "Voraussetzung: vorheriges Plate Solving (lädt WCS + Katalog)."))
        info.pack(fill="x", padx=16, pady=(14, 8))

        self.status_var = tk.StringVar(value="Bereit.")
        ctk.CTkLabel(self.window, textvariable=self.status_var,
                     text_color="gray").pack(fill="x", padx=16)

        btn_row = ctk.CTkFrame(self.window, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=10)
        self.start_button = ctk.CTkButton(
            btn_row, text="Analyse starten", width=150,
            command=self._start_analysis,
            fg_color="#1f6aa5", hover_color="#2a7ab5")
        self.start_button.pack(side="left")
        self.apply_button = ctk.CTkButton(
            btn_row, text="Als Ebene übernehmen", width=180,
            command=self._apply, state="disabled",
            fg_color="#2e7d4f", hover_color="#3a9160")
        self.apply_button.pack(side="left", padx=10)
        ctk.CTkButton(btn_row, text="Schließen", width=100,
                      command=self.window.destroy).pack(side="right")

        self.result_box = ctk.CTkTextbox(self.window, wrap="word",
                                         font=("Consolas", 12))
        self.result_box.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        self.result_box.insert("0.0", "Noch keine Analyse durchgefuehrt.")
        self.result_box.configure(state="disabled")

    # ==================== Analyse ====================

    def _set_result_text(self, text: str):
        self.result_box.configure(state="normal")
        self.result_box.delete("0.0", "end")
        self.result_box.insert("0.0", text)
        self.result_box.configure(state="disabled")

    def _start_analysis(self):
        if self._running:
            return
        tb = self.toolbox
        if getattr(tb, "working", None) is None:
            messagebox.showinfo("Kein Bild", "Bitte zuerst ein Bild laden.")
            return
        sol = getattr(tb, "wcs_solution", None)
        wcs = getattr(sol, "wcs", None) if sol is not None else None
        if wcs is None:
            messagebox.showinfo(
                "Keine WCS-Loesung",
                "Bitte zuerst ein Plate Solving durchfuehren — "
                "PCC benoetigt die WCS fuer die Sternzuordnung.")
            return

        # Katalog beschaffen (Cache oder von der Plate-Solve-Session)
        catalog = getattr(tb, "_gaia_catalog", None)
        if catalog is None and getattr(tb, "_gaia_catalog_path", ""):
            try:
                from core.catalog import GaiaCatalog
                catalog = GaiaCatalog(tb._gaia_catalog_path)
                tb._gaia_catalog = catalog
            except Exception as e:
                messagebox.showerror("Katalogfehler",
                                     f"Katalog konnte nicht geladen werden:\n{e}")
                return
        if catalog is None:
            messagebox.showinfo(
                "Kein Katalog",
                "Kein Gaia-Katalog geladen. Bitte zuerst ein Plate Solving "
                "mit Katalog durchfuehren.")
            return
        if getattr(catalog, "bp_rp", None) is None:
            messagebox.showwarning(
                "Katalog ohne Farbinformation",
                "Der geladene Katalog enthaelt keine BP/RP-Farben (altes "
                "Format v1).\n\nBitte den Katalog neu erstellen oder "
                "importieren — mit der aktuellen Version werden BP/RP "
                "automatisch mitgespeichert.")
            return

        image = tb.working.copy()
        self._running = True
        self.start_button.configure(state="disabled")
        self.apply_button.configure(state="disabled")
        self.status_var.set("Analyse läuft ...")
        self._set_result_text("Analyse läuft ...")

        def worker():
            try:
                from core.pcc import compute_pcc_gains

                def progress(frac, msg):
                    self._queue.put(("progress", frac, msg))

                result = compute_pcc_gains(image, wcs, catalog,
                                           progress_cb=progress)
                self._queue.put(("done", result))
            except Exception as e:
                self._queue.put(("error", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    self.status_var.set(f"{int(msg[1] * 100)} % — {msg[2]}")
                elif kind == "done":
                    self._running = False
                    self._result = msg[1]
                    self.start_button.configure(state="normal")
                    self.apply_button.configure(state="normal")
                    self.status_var.set("Analyse abgeschlossen.")
                    self._set_result_text(self._format_result(msg[1]))
                elif kind == "error":
                    self._running = False
                    self.start_button.configure(state="normal")
                    self.status_var.set("Analyse fehlgeschlagen.")
                    self._set_result_text(f"FEHLER:\n{msg[1]}")
        except queue.Empty:
            pass
        except Exception:
            pass
        try:
            self.window.after(100, self._poll)
        except Exception:
            pass

    @staticmethod
    def _format_result(r: dict) -> str:
        gr, gg, gb = r["gains"]
        a1, b1, rms1 = r["fit_bg"]
        a2, b2, rms2 = r["fit_rg"]
        return (
            f"Detektierte Sterne:      {r['n_detected']}\n"
            f"Zugeordnete Sterne:      {r['n_matched']}\n"
            f"Mit gueltiger Photometrie: {r['n_used']}\n"
            f"\n"
            f"Weissreferenz (BP-RP):   {r['white_reference']:.3f}\n"
            f"\n"
            f"Verstaerkungen:\n"
            f"  Rot:   {gr:.4f}\n"
            f"  Gruen: {gg:.4f}\n"
            f"  Blau:  {gb:.4f}\n"
            f"\n"
            f"Fit B-G vs. BP-RP:  a={a1:+.4f}  b={b1:+.4f}  "
            f"RMS={rms1:.4f}  (n={r['n_fit_bg']})\n"
            f"Fit R-G vs. BP-RP:  a={a2:+.4f}  b={b2:+.4f}  "
            f"RMS={rms2:.4f}  (n={r['n_fit_rg']})\n"
            f"\n"
            f"'Als Ebene uebernehmen' traegt die Verstaerkungen als\n"
            f"eigene Ebene in die Werkzeugkette ein (nachtraeglich\n"
            f"anpassbar ueber die Regler)."
        )

    # ==================== Uebernehmen ====================

    def _apply(self):
        if self._result is None:
            return
        gr, gg, gb = self._result["gains"]
        tb = self.toolbox
        tb._set_tool_params("pcc", {
            "r_gain": round(float(gr), 4),
            "g_gain": round(float(gg), 4),
            "b_gain": round(float(gb), 4),
            "mix": 1.0,
        })
        tb._enable_tool("pcc")
        try:
            tb._rebuild_layer_list()
        except Exception:
            pass
        tb._schedule_preview()
        self.status_var.set("Als Ebene 'PCC' uebernommen.")
