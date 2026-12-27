#!/usr/bin/env python3
"""
Test-Runner fuer PixelNebula.

Fuehrt alle Test-Suiten in tests/ nacheinander in eigenen Prozessen aus
und fasst die Ergebnisse zusammen.

Aufruf:
    py tests/run_all.py              alle Offline-Tests (ohne GUI)
    py tests/run_all.py --gui        zusaetzlich die GUI-Smoke-Tests
    py tests/run_all.py --online     zusaetzlich die Online-Tests (Netz noetig)
    py tests/run_all.py test_core    nur passende Suiten (Substring-Filter)

Exit-Code 0 = alle ausgefuehrten Suiten bestanden, 1 = mindestens eine
Suite fehlgeschlagen.

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
"""

import subprocess
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent


def collect_suites(with_gui: bool, with_online: bool, filters):
    suites = []
    for p in sorted(TESTS_DIR.glob("test_*.py")):
        name = p.name
        if name.startswith("test_real_") and not with_online:
            continue
        suites.append(p)
    if with_gui:
        suites.extend(sorted(TESTS_DIR.glob("gui*smoke.py")))
    if filters:
        suites = [p for p in suites if any(f.lower() in p.name.lower() for f in filters)]
    return suites


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    with_gui = "--gui" in sys.argv
    with_online = "--online" in sys.argv

    suites = collect_suites(with_gui, with_online, args)
    if not suites:
        print("Keine passenden Test-Suiten gefunden.")
        return 1

    print(f"PixelNebula Testlauf: {len(suites)} Suiten"
          + (" (mit GUI)" if with_gui else "")
          + (" (mit Online)" if with_online else ""))
    print("=" * 60)

    results = []
    total_start = time.time()
    for suite in suites:
        print(f"\n--- {suite.name} ---", flush=True)
        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, str(suite)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=900,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            ok = proc.returncode == 0
            # Suite-interne FAIL-Marker erkennen (manche Suiten exit-en mit 0)
            if "FAIL" in out and "[FAIL]" in out:
                ok = False
            if "Traceback" in out:
                ok = False
        except subprocess.TimeoutExpired:
            out = "TIMEOUT nach 900 s"
            ok = False
        duration = time.time() - start
        results.append((suite.name, ok, duration))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {suite.name} ({duration:.1f}s)")
        if not ok:
            tail = "\n".join(out.strip().splitlines()[-25:])
            print("  Letzte Ausgabe:\n" + "\n".join("  " + l for l in tail.splitlines()))

    print("\n" + "=" * 60)
    print("ZUSAMMENFASSUNG")
    n_fail = 0
    for name, ok, duration in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({duration:.1f}s)")
        if not ok:
            n_fail += 1
    total = time.time() - total_start
    print(f"\n{len(results) - n_fail}/{len(results)} Suiten bestanden "
          f"({total:.1f}s gesamt)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
