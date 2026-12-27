"""
Lokaler Gaia-DR3-Katalog fuer Plate Solving.

Magnitudenbegrenzter Ausschnitt des Gaia-DR3-Archivs in einem kompakten
Speicherformat (.npz) mit räumlichem Bin-Index für schnelle Kegelabfragen.
Eigenbewegungen koennen auf eine Beobachtungs-epoche propagiert werden
(Gaia-Referenzepoche 2016.0).

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

# Gaia DR3 Referenzepoche (Jahr)
GAIA_EPOCH = 2016.0

FORMAT_VERSION = 2

# Spalten im Speicherformat (alle nach Bin sortiert)
_COLUMNS = ("ra", "dec", "mag", "pmra", "pmdec")
# Optionale Zusatzspalte ab Format v2: BP-RP-Farbe (fuer PCC)


def _angdist_deg(ra1, dec1, ra2, dec2):
    """Vektorisierter Winkelabstand in Grad (arccos-Form, stabil geclippt)."""
    ra1 = np.radians(ra1)
    dec1 = np.radians(dec1)
    ra2 = math.radians(ra2)
    dec2 = math.radians(dec2)
    cosd = (np.sin(dec1) * math.sin(dec2)
            + np.cos(dec1) * math.cos(dec2) * np.cos(ra1 - ra2))
    return np.degrees(np.arccos(np.clip(cosd, -1.0, 1.0)))


class GaiaCatalog:
    """Lokaler, magnitudenbegrenzter Gaia-DR3-Katalog mit Bin-Index."""

    def __init__(self, path: str):
        self.path = str(path)
        data = np.load(self.path, allow_pickle=False)
        self.ra = data["ra"]
        self.dec = data["dec"]
        self.mag = data["mag"]
        self.pmra = data["pmra"] if "pmra" in data else np.zeros_like(self.mag)
        self.pmdec = data["pmdec"] if "pmdec" in data else np.zeros_like(self.mag)
        # Optionale BP-RP-Farbe (Format v2); None bei aelteren Katalogen
        self.bp_rp = data["bp_rp"] if "bp_rp" in data else None
        self.bin_keys = data["bin_keys"]
        self.bin_starts = data["bin_starts"]
        self.bin_size_deg = float(data["bin_size_deg"])
        self.meta = json.loads(str(data["meta"]))
        n_ra = max(1, int(round(360.0 / self.bin_size_deg)))
        self._n_ra_bins = n_ra
        self._n_dec_bins = max(1, int(round(180.0 / self.bin_size_deg)))

    # ==================== EIGENSCHAFTEN ====================

    def __len__(self) -> int:
        return int(self.ra.shape[0])

    def info(self) -> Dict[str, Any]:
        """Metadaten für die GUI-Anzeige."""
        return {
            "path": self.path,
            "count": len(self),
            "mag_limit": self.meta.get("mag_limit"),
            "bin_size_deg": self.bin_size_deg,
            "built": self.meta.get("built", ""),
            "source": self.meta.get("source", "gaiadr3.gaia_source"),
            "region": self.meta.get("region", "all-sky"),
        }

    # ==================== SPEICHERN ====================

    @staticmethod
    def save(path: str, ra: np.ndarray, dec: np.ndarray, mag: np.ndarray,
             pmra: Optional[np.ndarray] = None,
             pmdec: Optional[np.ndarray] = None,
             meta: Optional[Dict[str, Any]] = None,
             bin_size_deg: float = 1.0,
             bp_rp: Optional[np.ndarray] = None) -> str:
        """
        Speichert einen Katalog compact als .npz mit Bin-Index.
        Die Sterne werden nach Bin sortiert abgelegt.
        bp_rp (optional, Format v2): BP-RP-Farbe fuer photometrische
        Farbkalibrierung (PCC).
        """
        ra = np.asarray(ra, dtype=np.float64).ravel()
        dec = np.asarray(dec, dtype=np.float64).ravel()
        mag = np.asarray(mag, dtype=np.float32).ravel()
        n = ra.shape[0]
        if not (dec.shape[0] == n and mag.shape[0] == n):
            raise ValueError("ra/dec/mag müssen gleich lang sein")
        if pmra is None:
            pmra = np.zeros(n, dtype=np.float32)
        if pmdec is None:
            pmdec = np.zeros(n, dtype=np.float32)
        pmra = np.asarray(pmra, dtype=np.float32).ravel()
        pmdec = np.asarray(pmdec, dtype=np.float32).ravel()
        if bp_rp is not None:
            bp_rp = np.asarray(bp_rp, dtype=np.float32).ravel()
            if bp_rp.shape[0] != n:
                raise ValueError("bp_rp muss gleich lang sein wie ra/dec/mag")

        bs = float(bin_size_deg)
        n_ra = max(1, int(round(360.0 / bs)))
        n_dec = max(1, int(round(180.0 / bs)))

        # Bin-Schlüssel: dec_bin * n_ra + ra_bin (ra in [0, 360))
        dec_bin = np.clip(((dec + 90.0) / bs).astype(np.int64), 0, n_dec - 1)
        ra_wrapped = np.mod(ra, 360.0)
        ra_bin = np.clip((ra_wrapped / bs).astype(np.int64), 0, n_ra - 1)
        keys = dec_bin * n_ra + ra_bin

        order = np.argsort(keys, kind="stable")
        keys_sorted = keys[order]

        unique_keys, starts = np.unique(keys_sorted, return_index=True)
        bin_starts = np.concatenate([starts, [n]]).astype(np.int64)

        meta = dict(meta or {})
        meta.setdefault("format", FORMAT_VERSION)
        meta.setdefault("source", "gaiadr3.gaia_source")
        meta.setdefault("epoch", GAIA_EPOCH)
        meta.setdefault("built", datetime.now(timezone.utc).isoformat())
        meta["count"] = int(n)
        meta["bin_size_deg"] = bs

        arrays = dict(
            ra=ra[order], dec=dec[order], mag=mag[order],
            pmra=pmra[order], pmdec=pmdec[order],
            bin_keys=unique_keys.astype(np.int64),
            bin_starts=bin_starts,
            bin_size_deg=np.float64(bs),
            meta=np.str_(json.dumps(meta)),
        )
        if bp_rp is not None:
            arrays["bp_rp"] = bp_rp[order]
        np.savez(path, **arrays)
        return str(path)

    # ==================== KEGELABFRAGE ====================

    def _bin_key(self, dec_bin: int, ra_bin: int) -> int:
        return dec_bin * self._n_ra_bins + (ra_bin % self._n_ra_bins)

    def _candidates(self, ra_deg: float, dec_deg: float,
                    radius_deg: float) -> np.ndarray:
        """Index-Array aller Sterne in den überlappenden Bins (unkritisch
        groß, wird anschließend exakt gefiltert)."""
        bs = self.bin_size_deg
        r = float(radius_deg)
        d0 = max(-90.0, dec_deg - r)
        d1 = min(90.0, dec_deg + r)
        b0 = int(math.floor((d0 + 90.0) / bs))
        b1 = int(math.floor((d1 + 90.0) / bs))
        b0 = max(0, min(b0, self._n_dec_bins - 1))
        b1 = max(0, min(b1, self._n_dec_bins - 1))

        ra_center_bin = int(math.floor((ra_deg % 360.0) / bs))

        chunks = []
        for b in range(b0, b1 + 1):
            # konservative RA-Halbbreite: kleinstes |cos(dec)| im Bin
            dec_lo = -90.0 + b * bs
            dec_hi = dec_lo + bs
            edge = dec_lo if abs(dec_lo) > abs(dec_hi) else dec_hi
            cos_edge = max(abs(math.cos(math.radians(edge))), 0.05)
            dra = r / cos_edge
            span = int(math.ceil(dra / bs)) + 1  # +1 Bin Reserve
            for k in range(-span, span + 1):
                key = self._bin_key(b, ra_center_bin + k)
                loc = int(np.searchsorted(self.bin_keys, key))
                if loc < len(self.bin_keys) and self.bin_keys[loc] == key:
                    s = int(self.bin_starts[loc])
                    e = int(self.bin_starts[loc + 1])
                    if e > s:
                        chunks.append(np.arange(s, e, dtype=np.int64))
        if not chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(chunks)

    def cone_query(self, ra_deg: float, dec_deg: float, radius_deg: float,
                   epoch: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        Kegelabfrage um (ra, dec) mit Radius in Grad.

        Args:
            ra_deg, dec_deg: Zentrum (ICRS, Grad)
            radius_deg: Suchradius in Grad
            epoch: Optionale Beobachtungs-epoche (Jahr); Eigenbewegungen
                   werden von GAIA_EPOCH darauf propagiert

        Returns:
            Dict mit Arrays 'ra', 'dec', 'mag', 'pmra', 'pmdec'
        """
        idx = self._candidates(ra_deg, dec_deg, radius_deg)
        if idx.size == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_m = np.empty(0, dtype=np.float32)
            return {"ra": empty_f, "dec": empty_f, "mag": empty_m,
                    "pmra": empty_m, "pmdec": empty_m, "bp_rp": None}

        ra = self.ra[idx]
        dec = self.dec[idx]
        dist = _angdist_deg(ra, dec, ra_deg, dec_deg)
        keep = dist <= float(radius_deg)
        idx = idx[keep]

        ra = self.ra[idx].copy()
        dec = self.dec[idx].copy()
        mag = self.mag[idx].copy()
        pmra = self.pmra[idx].copy()
        pmdec = self.pmdec[idx].copy()

        if epoch is not None:
            dt = float(epoch) - GAIA_EPOCH
            if abs(dt) > 1e-9:
                # pmra enthaelt bei Gaia bereits den cos(dec)-Faktor
                cosdec = np.clip(np.cos(np.radians(dec)), 0.05, None)
                ra = np.mod(ra + (pmra.astype(np.float64) * dt / 3.6e6) / cosdec, 360.0)
                dec = dec + pmdec.astype(np.float64) * dt / 3.6e6
                dec = np.clip(dec, -90.0, 90.0)

        return {"ra": ra, "dec": dec, "mag": mag,
                "pmra": pmra, "pmdec": pmdec,
                "bp_rp": (self.bp_rp[idx].copy()
                          if self.bp_rp is not None else None)}

    # ==================== DOWNLOAD (TAP) ====================

    @staticmethod
    def build(output_path: str, mag_limit: float = 15.0,
              cone: Optional[Tuple[float, float, float]] = None,
              dec_band_deg: float = 5.0,
              bin_size_deg: float = 1.0,
              progress_cb: Optional[Callable[[float, str], None]] = None,
              log_cb: Optional[Callable[[str], None]] = None) -> str:
        """
        Laedt einen magnitudenbegrenzten Ausschnitt von gaiadr3.gaia_source
        ueber das ESA-TAP-Portal und speichert ihn lokal.

        Args:
            output_path: Zieldatei (.npz)
            mag_limit: Magnitudengrenze (phot_g_mean_mag < mag_limit)
            cone: Optionales (ra_deg, dec_deg, radius_deg) fuer Kegel-
                  ausschnitt statt Gesamthimmel
            dec_band_deg: Deklinationsband-Breite fuer die Einzelabfragen
            bin_size_deg: Kantenlaenge der Index-Bins in Grad
            progress_cb: callback(fortschritt 0..1, meldung)
            log_cb: callback(meldung)

        Returns:
            Pfad der gespeicherten Katalogdatei
        """
        try:
            from astroquery.gaia import Gaia
        except ImportError as e:
            raise ImportError(
                "astroquery ist nicht installiert (pip install astroquery)."
            ) from e

        def log(msg: str):
            if log_cb:
                log_cb(msg)

        def progress(frac: float, msg: str):
            if progress_cb:
                progress_cb(frac, msg)

        mag_limit = float(mag_limit)
        bands = []
        d = -90.0
        while d < 90.0:
            bands.append((d, min(90.0, d + float(dec_band_deg))))
            d += float(dec_band_deg)

        all_ra, all_dec, all_mag, all_pmra, all_pmdec, all_bp_rp = \
            [], [], [], [], [], []
        total_bands = len(bands)

        for i, (d0, d1) in enumerate(bands):
            where = (f"dec >= {d0:.6f} AND dec < {d1:.6f} "
                     f"AND phot_g_mean_mag < {mag_limit:.3f}")
            if cone is not None:
                cra, cdec, crad = cone
                where += (f" AND CONTAINS(POINT('ICRS', ra, dec), "
                          f"CIRCLE('ICRS', {cra:.6f}, {cdec:.6f}, {crad:.6f})) = 1")
            adql = ("SELECT source_id, ra, dec, phot_g_mean_mag, pmra, pmdec, "
                    "phot_bp_mean_mag, phot_rp_mean_mag "
                    "FROM gaiadr3.gaia_source WHERE " + where)
            frac = i / max(total_bands, 1)
            progress(frac, f"Band {i + 1}/{total_bands} (Dec {d0:.0f}..{d1:.0f}) ...")
            log(f"ADQL: Dec {d0:.1f}..{d1:.1f}, G<{mag_limit}")

            result = None
            last_err = None
            for attempt in range(3):
                try:
                    job = Gaia.launch_job_async(adql)
                    result = job.get_results()
                    break
                except Exception as e:  # Netzwerk/Archiv-Fehler: erneut versuchen
                    last_err = e
                    log(f"Versuch {attempt + 1} fehlgeschlagen: {e}")
            if result is None:
                raise RuntimeError(
                    f"Download für Dec {d0}..{d1} fehlgeschlagen: {last_err}")

            n = len(result)
            log(f"  -> {n} Quellen")
            if n > 0:
                all_ra.append(np.asarray(result["ra"], dtype=np.float64))
                all_dec.append(np.asarray(result["dec"], dtype=np.float64))
                all_mag.append(np.asarray(result["phot_g_mean_mag"], dtype=np.float32))
                # pmra/pmdec koennen null sein -> 0 fuellen
                pmra = np.asarray(result["pmra"], dtype=np.float64)
                pmdec = np.asarray(result["pmdec"], dtype=np.float64)
                pmra = np.nan_to_num(pmra, nan=0.0).astype(np.float32)
                pmdec = np.nan_to_num(pmdec, nan=0.0).astype(np.float32)
                all_pmra.append(pmra)
                all_pmdec.append(pmdec)
                # BP-RP-Farbe fuer PCC (NaN bleiben erhalten, PCC filtert)
                try:
                    bp = np.asarray(result["phot_bp_mean_mag"], dtype=np.float64)
                    rp = np.asarray(result["phot_rp_mean_mag"], dtype=np.float64)
                    all_bp_rp.append((bp - rp).astype(np.float32))
                except Exception:
                    all_bp_rp.append(np.full(n, np.nan, dtype=np.float32))

        progress(0.97, "Index wird aufgebaut ...")
        if not all_ra:
            raise RuntimeError("Der Download lieferte keine Quellen — "
                               "bitte Magnitudenlimit/Region pruefen.")

        ra = np.concatenate(all_ra)
        dec = np.concatenate(all_dec)
        mag = np.concatenate(all_mag)
        pmra = np.concatenate(all_pmra)
        pmdec = np.concatenate(all_pmdec)
        bp_rp = (np.concatenate(all_bp_rp) if all_bp_rp else None)

        meta = {
            "mag_limit": mag_limit,
            "region": ("cone %.4f %.4f r=%.4f" % cone) if cone else "all-sky",
            "dec_band_deg": float(dec_band_deg),
            "has_bp_rp": bp_rp is not None,
        }
        GaiaCatalog.save(output_path, ra, dec, mag, pmra, pmdec,
                         meta=meta, bin_size_deg=bin_size_deg, bp_rp=bp_rp)
        progress(1.0, f"Fertig: {len(ra)} Quellen -> {output_path}")
        log(f"Gespeichert: {output_path} ({len(ra)} Quellen)")
        return str(output_path)

    # ==================== XML/VOTABLE-IMPORT ====================

    @staticmethod
    def import_votable(xml_path: str, output_path: str,
                       mag_limit: Optional[float] = None,
                       bin_size_deg: float = 1.0,
                       progress_cb: Optional[Callable[[float, str], None]] = None,
                       log_cb: Optional[Callable[[str], None]] = None) -> str:
        """
        Importiert einen Gaia-Katalog aus einer XML/VOTable-Datei
        (z. B. Download aus dem Gaia-Archiv-Webinterface) und speichert
        ihn im lokalen .npz-Format mit Bin-Index.

        Erkannte Spalten (case-insensitiv):
            ra  : ra, ra_icrs, raj2000
            dec : dec, dec_icrs, dej2000
            mag : phot_g_mean_mag, gmag, mag (optional)
            pm  : pmra/pmra_masyr, pmdec/pmdec_masyr (optional, NaN -> 0)

        Args:
            xml_path: Pfad zur XML/VOTable-Datei
            output_path: Zieldatei (.npz)
            mag_limit: Optionaler Magnitudenfilter (phot_g_mean_mag < limit)
            bin_size_deg: Kantenlaenge der Index-Bins in Grad
            progress_cb: callback(fortschritt 0..1, meldung)
            log_cb: callback(meldung)

        Returns:
            Pfad der gespeicherten Katalogdatei
        """
        try:
            from astropy.table import Table
        except ImportError as e:
            raise ImportError("astropy wird fuer den VOTable-Import benoetigt.") from e

        def log(msg: str):
            if log_cb:
                log_cb(msg)

        def progress(frac: float, msg: str):
            if progress_cb:
                progress_cb(frac, msg)

        progress(0.1, "Lese XML/VOTable ...")
        log(f"Datei: {xml_path}")
        table = Table.read(xml_path, format="votable")
        n_rows = len(table)
        log(f"{n_rows} Zeilen, Spalten: {', '.join(table.colnames)}")

        # Spalten case-insensitiv zuordnen
        lower = {name.lower(): name for name in table.colnames}

        def pick(*candidates):
            for c in candidates:
                if c.lower() in lower:
                    return lower[c.lower()]
            return None

        ra_col = pick("ra", "ra_icrs", "raj2000")
        dec_col = pick("dec", "dec_icrs", "dej2000")
        mag_col = pick("phot_g_mean_mag", "gmag", "mag", "phot_g_mag")
        pmra_col = pick("pmra", "pm_ra", "pmra_masyr")
        pmdec_col = pick("pmdec", "pm_dec", "pmdec_masyr")
        bp_col = pick("phot_bp_mean_mag", "bp_mag", "phot_bp_mag")
        rp_col = pick("phot_rp_mean_mag", "rp_mag", "phot_rp_mag")
        bp_rp_col = pick("bp_rp", "bp-rp")
        if ra_col is None or dec_col is None:
            raise ValueError(
                "Keine RA/Dec-Spalten in der XML-Datei gefunden. "
                f"Verfuegbare Spalten: {table.colnames}")

        progress(0.4, "Konvertiere Spalten ...")
        ra = np.asarray(table[ra_col], dtype=np.float64).ravel()
        dec = np.asarray(table[dec_col], dtype=np.float64).ravel()
        if mag_col is not None:
            mag = np.asarray(table[mag_col], dtype=np.float64).ravel()
        else:
            mag = np.full(ra.shape, np.nan)
        if pmra_col is not None:
            pmra = np.asarray(table[pmra_col], dtype=np.float64).ravel()
        else:
            pmra = np.zeros(ra.shape)
        if pmdec_col is not None:
            pmdec = np.asarray(table[pmdec_col], dtype=np.float64).ravel()
        else:
            pmdec = np.zeros(ra.shape)

        # BP-RP-Farbe (optional, fuer photometrische Farbkalibrierung)
        bp_rp = None
        if bp_rp_col is not None:
            bp_rp = np.asarray(table[bp_rp_col], dtype=np.float64).ravel()
        elif bp_col is not None and rp_col is not None:
            bp = np.asarray(table[bp_col], dtype=np.float64).ravel()
            rp = np.asarray(table[rp_col], dtype=np.float64).ravel()
            bp_rp = bp - rp

        # Ungueltige Zeilen herausfiltern
        valid = np.isfinite(ra) & np.isfinite(dec)
        if mag_col is not None:
            valid &= np.isfinite(mag)
            if mag_limit is not None:
                valid &= mag < float(mag_limit)
        n_valid = int(valid.sum())
        log(f"{n_valid} gueltige Zeilen nach Filterung")
        if n_valid == 0:
            raise ValueError("Keine gueltigen Zeilen uebrig (Filter zu streng?)")

        ra = ra[valid]
        dec = dec[valid]
        if mag_col is not None:
            mag_out = mag[valid].astype(np.float32)
            meta_limit = (float(mag_limit) if mag_limit is not None
                          else float(np.ceil(mag[valid].max())))
        else:
            mag_out = np.zeros(n_valid, dtype=np.float32)
            meta_limit = None
        pmra_out = np.nan_to_num(pmra[valid], nan=0.0).astype(np.float32)
        pmdec_out = np.nan_to_num(pmdec[valid], nan=0.0).astype(np.float32)
        bp_rp_out = (np.asarray(bp_rp[valid], dtype=np.float32)
                     if bp_rp is not None else None)

        progress(0.8, "Baue Index auf ...")
        meta = {
            "mag_limit": meta_limit,
            "region": "votable-import",
            "source_file": Path(xml_path).name,
            "has_bp_rp": bp_rp_out is not None,
        }
        GaiaCatalog.save(output_path, ra, dec, mag_out, pmra_out, pmdec_out,
                         meta=meta, bin_size_deg=bin_size_deg, bp_rp=bp_rp_out)
        progress(1.0, f"Fertig: {n_valid} Quellen -> {output_path}")
        log(f"Importiert: {n_valid} Quellen -> {output_path}")
        return str(output_path)
