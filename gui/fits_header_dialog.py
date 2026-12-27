"""
FITS-Header-Browser fuer PixelNebula.

Zeigt die Header-Karten aller HDUs einer FITS-Datei an und erlaubt
das Bearbeiten von Kartenwerten (Doppelklick) sowie das Zurueck-
Schreiben in die Datei.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Optional

import customtkinter as ctk


class FitsHeaderDialog:
    """Header-Browser/Editor fuer FITS-Dateien."""

    def __init__(self, master, initial_path: Optional[str] = None):
        self.window = ctk.CTkToplevel(master)
        self.window.title("FITS-Header-Browser")
        self.window.geometry("980x640")
        self.window.minsize(640, 420)
        self.window.transient(master)

        self.path: Optional[str] = None
        self._hdul = None          # geoeffnete HDUList (update mode)
        self._dirty = False

        self._build_ui()
        if initial_path:
            self._open(initial_path)

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

    # ==================== UI ====================

    def _build_ui(self):
        top = ctk.CTkFrame(self.window, corner_radius=0)
        top.pack(fill="x")
        ctk.CTkButton(top, text="Datei öffnen...", width=130,
                      command=self._choose_file).pack(side="left", padx=10, pady=10)
        self.file_var = tk.StringVar(value="Keine Datei geladen")
        ctk.CTkLabel(top, textvariable=self.file_var, text_color="gray").pack(
            side="left", padx=10)
        ctk.CTkButton(top, text="Speichern", width=100,
                      command=self._save, fg_color="#2e7d4f",
                      hover_color="#3a9160").pack(side="right", padx=10)
        ctk.CTkButton(top, text="Schließen", width=100,
                      command=self._on_close).pack(side="right", padx=4)

        hdu_row = ctk.CTkFrame(self.window, fg_color="transparent")
        hdu_row.pack(fill="x", padx=10, pady=(4, 0))
        ctk.CTkLabel(hdu_row, text="HDU:").pack(side="left")
        self.hdu_var = tk.StringVar(value="")
        self.hdu_menu = ctk.CTkOptionMenu(
            hdu_row, variable=self.hdu_var, values=[""],
            command=lambda _v: self._fill_tree(), width=280)
        self.hdu_menu.pack(side="left", padx=8)
        self.count_var = tk.StringVar(value="")
        ctk.CTkLabel(hdu_row, textvariable=self.count_var,
                     text_color="gray").pack(side="right")

        # Treeview mit dark style (wie im Hauptfenster)
        from gui.main_window import setup_dark_treeview_style
        setup_dark_treeview_style()
        tree_frame = ctk.CTkFrame(self.window, corner_radius=0)
        tree_frame.pack(fill="both", expand=True, padx=10, pady=10)
        self.tree = ttk.Treeview(
            tree_frame, columns=("value", "comment"), show="tree headings",
            selectmode="browse")
        self.tree.heading("#0", text="Keyword")
        self.tree.heading("value", text="Wert")
        self.tree.heading("comment", text="Kommentar")
        self.tree.column("#0", width=220, stretch=False)
        self.tree.column("value", width=420)
        self.tree.column("comment", width=280)
        sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-Button-1>", self._on_edit)

        hint = ctk.CTkLabel(
            self.window,
            text="Doppelklick auf eine Karte zum Bearbeiten des Werts. "
                 "Strukturelle Karten (SIMPLE, BITPIX, NAXIS*, EXTEND, ...) sind schreibgeschützt.",
            text_color="gray")
        hint.pack(fill="x", padx=10, pady=(0, 8))

    # ==================== Laden ====================

    def _choose_file(self):
        path = filedialog.askopenfilename(
            title="FITS-Datei öffnen",
            filetypes=[("FITS", "*.fits *.fit *.fts"), ("Alle Dateien", "*.*")])
        if path:
            self._open(path)

    def _open(self, path: str):
        self._close_hdul()
        try:
            from astropy.io import fits
            self._hdul = fits.open(path, mode="update")
        except Exception as e:
            messagebox.showerror("Fehler", f"FITS konnte nicht geöffnet werden:\n{e}")
            self._hdul = None
            return
        self.path = path
        self._dirty = False
        self.file_var.set(Path(path).name)
        names = []
        for i, hdu in enumerate(self._hdul):
            label = f"{i}: {hdu.name}"
            if hdu.data is not None and hasattr(hdu.data, "shape"):
                label += f" {tuple(hdu.data.shape)}"
            names.append(label)
        self.hdu_menu.configure(values=names)
        self.hdu_var.set(names[0])
        self._fill_tree()

    def _close_hdul(self):
        if self._hdul is not None:
            try:
                self._hdul.close()
            except Exception:
                pass
            self._hdul = None

    # ==================== Anzeige ====================

    def _current_hdu_index(self) -> int:
        try:
            return int(self.hdu_var.get().split(":", 1)[0])
        except Exception:
            return 0

    def _fill_tree(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        if self._hdul is None:
            self.count_var.set("")
            return
        idx = self._current_hdu_index()
        try:
            header = self._hdul[idx].header
        except Exception:
            return
        n = 0
        for card in header.cards:
            keyword = card.keyword
            value = "" if card.value is None else str(card.value)
            comment = card.comment or ""
            self.tree.insert("", "end", text=keyword,
                             values=(value, comment))
            n += 1
        self.count_var.set(f"{n} Karten")

    # ==================== Bearbeiten ====================

    _READONLY = {"SIMPLE", "BITPIX", "NAXIS", "EXTEND", "XTENSION", "PCOUNT",
                 "GCOUNT", "TFIELDS", "BSCALE", "BZERO"}

    def _on_edit(self, _event):
        sel = self.tree.selection()
        if not sel or self._hdul is None:
            return
        item = sel[0]
        keyword = self.tree.item(item, "text")
        if keyword in self._READONLY or keyword.startswith("NAXIS"):
            messagebox.showinfo("Schreibgeschützt",
                                f"{keyword} ist eine strukturelle Karte "
                                f"und kann hier nicht geändert werden.")
            return
        old_value = self.tree.item(item, "values")[0]
        # Einfacher Eingabe-Dialog
        dlg = ctk.CTkToplevel(self.window)
        dlg.title(f"Karte bearbeiten: {keyword}")
        dlg.geometry("520x150")
        dlg.transient(self.window)
        dlg.grab_set()
        ctk.CTkLabel(dlg, text=f"Neuer Wert für {keyword}:").pack(
            anchor="w", padx=14, pady=(14, 4))
        var = tk.StringVar(value=old_value)
        entry = ctk.CTkEntry(dlg, textvariable=var, width=480)
        entry.pack(padx=14)
        entry.focus_set()

        def apply():
            self._set_card(keyword, var.get(), item)
            dlg.destroy()

        btn_row = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=12)
        ctk.CTkButton(btn_row, text="Übernehmen", width=110,
                      command=apply).pack(side="right", padx=4)
        ctk.CTkButton(btn_row, text="Abbrechen", width=110,
                      command=dlg.destroy).pack(side="right")
        dlg.bind("<Return>", lambda e: apply())
        dlg.bind("<Escape>", lambda e: dlg.destroy())

    def _set_card(self, keyword: str, raw: str, item) -> None:
        idx = self._current_hdu_index()
        header = self._hdul[idx].header
        # Wert-Typ erkennen: Zahl, Boolean, sonst String
        value = raw
        try:
            if raw.strip().upper() in ("T", "TRUE"):
                value = True
            elif raw.strip().upper() in ("F", "FALSE"):
                value = False
            elif "." in raw or "e" in raw.lower():
                value = float(raw)
            else:
                value = int(raw)
        except (ValueError, TypeError):
            value = raw  # String
        try:
            header[keyword] = value
            self._dirty = True
            self.tree.item(item, values=(str(value),
                                         self.tree.item(item, "values")[1]))
        except Exception as e:
            messagebox.showerror("Fehler", f"Karte konnte nicht gesetzt werden:\n{e}")

    # ==================== Speichern ====================

    def _save(self):
        if self._hdul is None:
            messagebox.showinfo("Keine Datei", "Bitte zuerst eine FITS-Datei öffnen.")
            return
        try:
            self._hdul.flush()
            self._dirty = False
            messagebox.showinfo("Gespeichert",
                                f"Header wurden in {Path(self.path).name} geschrieben.")
        except Exception as e:
            messagebox.showerror("Fehler", f"Speichern fehlgeschlagen:\n{e}")

    def _on_close(self):
        if self._dirty:
            if not messagebox.askyesno(
                    "Ungespeicherte Änderungen",
                    "Es gibt ungespeicherte Header-Änderungen.\n"
                    "Wirklich schließen ohne zu speichern?"):
                return
        self._close_hdul()
        self.window.destroy()
