"""Tests fuer Projekt-Exclusions (Blink), Versions-Sync, Logging und FITS-Header."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="pn_misc_"))

print("=== 1. Projekt-Roundtrip mit ausgeschlossenen Frames ===")
from core.project import Project, ProjectManager

p = Project(name="Blink-Test")
p.light_files = [str(TMP / "a.tiff"), str(TMP / "b.tiff"), str(TMP / "c.tiff")]
p.excluded_light_files = [str(TMP / "b.tiff")]
proj_path = TMP / "proj.pnb"
assert ProjectManager.save_project(p, str(proj_path))
p2 = ProjectManager.load_project(str(proj_path))
assert p2 is not None
assert p2.excluded_light_files == p.excluded_light_files
assert p2.light_files == p.light_files
# Abwaertskompatibilitaet: altes Projekt ohne Exclusions-Feld
data = json.loads(proj_path.read_text(encoding="utf-8"))
del data["excluded_light_files"]
old_path = TMP / "alt.pnb"
old_path.write_text(json.dumps(data), encoding="utf-8")
p3 = ProjectManager.load_project(str(old_path))
assert p3 is not None and p3.excluded_light_files == [], "Default fehlt"
print("[PASS] Roundtrip + Abwaertskompatibilitaet")

print("=== 2. Processor filtert ausgeschlossene Frames ===")
import inspect
from core.processor import StackingProcessor

src = inspect.getsource(StackingProcessor.process_project)
assert "excluded_light_files" in src
assert "f for f in project.light_files if f not in excluded" in src
print("[PASS] Filter-Logik vorhanden")

print("=== 3. Versions-Sync --check ===")
r = subprocess.run([sys.executable, str(ROOT / "tools" / "sync_version.py"), "--check"],
                   cwd=str(ROOT), capture_output=True, text=True)
assert r.returncode == 0, f"sync_version --check fehlgeschlagen:\n{r.stdout}\n{r.stderr}"
import _version
iss_text = (ROOT / "PixelNebula.iss").read_text(encoding="utf-8")
assert f'#define AppVersion "{_version.__version__}"' in iss_text
vi_text = (ROOT / "version_info.txt").read_text(encoding="utf-8")
assert _version.four_part() in vi_text
print(f"[PASS] Alle Versionsstellen konsistent ({_version.__version__})")

print("=== 4. help_dialog importiert Version aus _version ===")
from gui.help_dialog import APP_VERSION
assert APP_VERSION == _version.__version__, \
    f"GUI-Version {APP_VERSION} != {_version.__version__}"
print(f"[PASS] APP_VERSION = {APP_VERSION}")

print("=== 5. Logging ===")
from core.applog import setup_logging, get_logger, log_file, user_data_dir

logger = setup_logging()
logger.info("Test-Eintrag")
get_logger("test").warning("Test-Warnung")
assert log_file().exists(), "Logdatei wurde nicht erstellt"
content = log_file().read_text(encoding="utf-8", errors="replace")
assert "Test-Eintrag" in content, "Log-Eintrag fehlt in der Datei"
assert user_data_dir().exists()
print(f"[PASS] Logdatei: {log_file()}")

print("=== 6. FITS-Header-Mechanik (wie im Header-Browser) ===")
from astropy.io import fits

fits_path = TMP / "test.fits"
hdu = fits.PrimaryHDU(data=np.zeros((10, 10), dtype=np.float32))
hdu.header["OBJECT"] = "M31"
hdu.header["EXPTIME"] = 120.0
hdu.writeto(fits_path)

# Wie der Dialog: update mode, Karte setzen, flush
with fits.open(fits_path, mode="update") as hdul:
    hdul[0].header["OBJECT"] = "M42"
    hdul[0].header["NEWKEY"] = 42
    hdul.flush()
with fits.open(fits_path) as hdul:
    assert hdul[0].header["OBJECT"] == "M42"
    assert hdul[0].header["NEWKEY"] == 42
    assert hdul[0].header["EXPTIME"] == 120.0
print("[PASS] FITS-Header lesen/schreiben")

print("=== 7. Dialog-Module kompilieren ===")
import py_compile
for mod in ["gui/blink_dialog.py", "gui/fits_header_dialog.py",
            "gui/pcc_dialog.py", "core/pcc.py", "core/dso_catalog.py",
            "core/applog.py", "gui/main_window.py", "gui/astro_toolbox.py"]:
    py_compile.compile(str(ROOT / mod), doraise=True)
print("[PASS] alle neuen/geaenderten Module kompilieren")

print("\nALLE MIX-TESTS BESTANDEN")
