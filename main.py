#!/usr/bin/env python3
"""
PixelNebula - Astrofotografie Stacking Programm
Hauptentry Point

Für Windows x64 / AMD64

Copyright (C) 2025  CHFDev - Christian Franke

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys
import os

# Füge das Projektverzeichnis zum Pfad hinzu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import run_gui
from core.applog import setup_logging, install_excepthook


def main():
    """Hauptfunktion"""
    logger = setup_logging()
    install_excepthook(logger)
    try:
        import _version
        version = _version.__version__
    except Exception:
        version = "?"
    logger.info("PixelNebula %s startet", version)

    print("=" * 50)
    print("  PixelNebula - Astrofotografie Stacking")
    print("  (C) 2025 CHFDev - Christian Franke")
    print("  Lizenz: GNU GPL v3.0")
    print("=" * 50)
    print()

    try:
        run_gui()
    except KeyboardInterrupt:
        print("\nProgramm beendet.")
        sys.exit(0)
    except Exception as e:
        logger.exception("Fehler im Hauptprogramm")
        print(f"Fehler: {e}")
        sys.exit(1)
    finally:
        logger.info("PixelNebula beendet")


if __name__ == "__main__":
    main()
