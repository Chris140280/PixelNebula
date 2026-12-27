"""GUI-Test: XML-Import-Ablauf im Plate-Solve-Dialog (Dateidialoge simuliert)."""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import tempfile
import time
from pathlib import Path

import numpy as np
import customtkinter as ctk
import tkinter.filedialog as fd

ctk.set_appearance_mode("dark")
root = ctk.CTk()
root.withdraw()

from gui.astro_toolbox import AstroToolboxWindow

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        time.sleep(0.02)


TMP = Path(tempfile.mkdtemp(prefix="pn_xmlgui_"))

# Synthetische VOTable-Xml
rows = [(56.75, 24.12, 10.5, 1.5, -2.0), (56.80, 24.10, 12.3, 0.0, 0.0),
        (57.10, 23.90, 14.9, -3.2, 1.1), (100.0, -20.0, 9.9, 5.0, 5.0)]
trs = []
for i, (r, d, m, pmra, pmdec) in enumerate(rows):
    trs.append(f"<TR><TD>{i+1}</TD><TD>{r}</TD><TD>{d}</TD><TD>{m}</TD>"
               f"<TD>{pmra}</TD><TD>{pmdec}</TD></TR>")
xml = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
       "<VOTABLE version=\"1.3\" xmlns=\"http://www.ivoa.net/xml/VOTable/v1.3\">\n"
       "<RESOURCE><TABLE>\n"
       "<FIELD name=\"source_id\" datatype=\"long\"/>\n"
       "<FIELD name=\"ra\" datatype=\"double\" unit=\"deg\"/>\n"
       "<FIELD name=\"dec\" datatype=\"double\" unit=\"deg\"/>\n"
       "<FIELD name=\"phot_g_mean_mag\" datatype=\"float\" unit=\"mag\"/>\n"
       "<FIELD name=\"pmra\" datatype=\"float\" unit=\"mas/yr\"/>\n"
       "<FIELD name=\"pmdec\" datatype=\"float\" unit=\"mas/yr\"/>\n"
       "<DATA><TABLEDATA>" + "".join(trs) + "</TABLEDATA></DATA>\n"
       "</TABLE></RESOURCE></VOTABLE>")
xml_path = TMP / "import.xml"
xml_path.write_text(xml, encoding="utf-8")
npz_path = TMP / "imported.npz"

print("=== 1. Dialog oeffnen ===")
tb = AstroToolboxWindow(root)
img = np.full((100, 100), 0.1, dtype=np.float32)
tb._set_image(img, "Testbild")
pump(0.5)
tb._open_platesolve()
pump(0.8)
dlg = tb._ps_dialog
check("Dialog offen", dlg is not None)

print("=== 2. XML-Import mit simulierten Dateidialogen ===")
orig_open = fd.askopenfilename
orig_save = fd.asksaveasfilename
fd.askopenfilename = lambda **kw: str(xml_path)
fd.asksaveasfilename = lambda **kw: str(npz_path)
try:
    dlg._on_import_xml()
finally:
    fd.askopenfilename = orig_open
    fd.asksaveasfilename = orig_save
pump(4.0)

check("Import: Katalog geladen", dlg.catalog is not None
      and len(dlg.catalog) == len(rows),
      f"({len(dlg.catalog) if dlg.catalog else 0})")
check("Import: npz erstellt", npz_path.exists())
check("Import: Pfad gesetzt", dlg.catalog_path_var.get() == str(npz_path))
check("Import: Info aktualisiert", "Sterne" in dlg.catalog_info_var.get(),
      f"({dlg.catalog_info_var.get()[:60]})")
check("Import: Toolbox-Cache gesetzt", tb._gaia_catalog is dlg.catalog)
check("Import: Status fertig", "fertig" in dlg.build_status_var.get().lower()
      or "Import" in dlg.build_status_var.get(),
      f"({dlg.build_status_var.get()})")
check("Import: Builder sichtbar (Fortschritt)", dlg.builder_visible.get() is True)

print("=== 3. Import-Abbruch (Dialog abgebrochen) ===")
fd.askopenfilename = lambda **kw: ""  # Abbruch
try:
    dlg._on_import_xml()
finally:
    fd.askopenfilename = orig_open
pump(0.5)
check("Abbruch: kein Fehler, Katalog unveraendert",
      dlg.catalog is not None and len(dlg.catalog) == len(rows))

print("=== 4. Aufraeumen ===")
dlg._on_close()
pump(0.3)
tb._on_close()
pump(0.3)
root.destroy()

print()
if FAIL:
    print(f"FEHLER: {FAIL}")
    sys.exit(1)
print("GUI-XML-IMPORT-TEST BESTANDEN")
