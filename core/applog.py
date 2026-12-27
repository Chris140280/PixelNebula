"""
Logging, Benutzerverzeichnis und Crash-Behandlung fuer PixelNebula.

- Rotierende Logdatei unter %APPDATA%/PixelNebula/logs/pixelnebula.log
  (bzw. ~/.config/PixelNebula/logs unter Linux/macOS)
- Globale Exception-Hooks: unbehandelte Fehler werden geloggt und dem
  Benutzer als Dialog angezeigt (Hauptthread); Worker-Thread-Fehler
  werden nur geloggt.
- user_data_dir() liefert das Verzeichnis fuer Autosave etc.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import logging
import logging.handlers
import os
import sys
import threading
import traceback
from pathlib import Path

APP_NAME = "PixelNebula"
LOG_NAME = "pixelnebula.log"

_configured = False


def user_data_dir() -> Path:
    """Benutzerverzeichnis fuer Autosave, Logs etc. (wird angelegt)."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    d = Path(base) / APP_NAME
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return d


def log_dir() -> Path:
    d = user_data_dir() / "logs"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return d


def log_file() -> Path:
    return log_dir() / LOG_NAME


def setup_logging() -> logging.Logger:
    """Initialisiert das Root-Logging (einmalig)."""
    global _configured
    logger = logging.getLogger(APP_NAME.lower())
    if _configured:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    try:
        fh = logging.handlers.RotatingFileHandler(
            log_file(), maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        logger.addHandler(fh)
    except Exception:
        pass  # Logdatei nicht schreibbar -> nur Konsole

    try:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        logger.addHandler(sh)
    except Exception:
        pass

    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Benannter Logger unterhalb des PixelNebula-Loggers."""
    return logging.getLogger(f"{APP_NAME.lower()}.{name}")


def _format_exc(exc_type, exc, tb) -> str:
    return "".join(traceback.format_exception(exc_type, exc, tb))


def install_excepthook(logger: logging.Logger = None,
                       show_dialog: bool = True) -> None:
    """
    Installiert globale Exception-Hooks.

    Hauptthread-Fehler: loggen + optional Crash-Dialog mit Logpfad.
    Worker-Thread-Fehler: nur loggen (kein Dialog-Spam).
    """
    logger = logger or logging.getLogger(APP_NAME.lower())

    def _crash_dialog(exc_type, exc) -> None:
        if not show_dialog:
            return
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            try:
                messagebox.showerror(
                    f"{APP_NAME} — unerwarteter Fehler",
                    f"{APP_NAME} ist auf einen Fehler gestoßen:\n\n"
                    f"{exc_type.__name__}: {exc}\n\n"
                    f"Details wurden in die Logdatei geschrieben:\n{log_file()}\n\n"
                    f"Bitte berichten Sie den Fehler mit der Logdatei.")
            finally:
                root.destroy()
        except Exception:
            pass

    def _hook(exc_type, exc, tb) -> None:
        try:
            logger.critical("Unbehandelte Ausnahme (Hauptthread):\n%s",
                            _format_exc(exc_type, exc, tb))
        except Exception:
            pass
        _crash_dialog(exc_type, exc)

    def _thread_hook(args) -> None:
        try:
            logger.error("Unbehandelte Ausnahme in Thread %s:\n%s",
                         args.thread.name if args.thread else "?",
                         _format_exc(args.exc_type, args.exc_value,
                                     args.exc_traceback))
        except Exception:
            pass

    sys.excepthook = _hook
    try:
        threading.excepthook = _thread_hook
    except Exception:
        pass
