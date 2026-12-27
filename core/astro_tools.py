"""
Astro Tools Module
Werkzeuge zur Astro-Bildbearbeitung: Stern-Erkennung und -Entfernung,
Gradienten-Korrektur, Entrauschung, Dekonvolution, Schaerfung und Stretching

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import math
import numpy as np
import cv2
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from astropy.stats import sigma_clip, sigma_clipped_stats
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False

try:
    from photutils.detection import DAOStarFinder
    PHOTUTILS_AVAILABLE = True
except ImportError:
    PHOTUTILS_AVAILABLE = False

try:
    from skimage.restoration import richardson_lucy
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


class AstroTools:
    """
    Astro-Bildbearbeitungs-Werkzeuge.

    Alle Methoden sind statisch und robust gegen 2D-Bilder (H, W) sowie
    RGB-Bilder (H, W, 3). Wo nicht anders angegeben, wird mit float32
    gerechnet und die Eingangs-Skala beibehalten.
    """

    # Umrechnungsfaktor Sigma -> FWHM (2 * sqrt(2 * ln 2))
    FWHM_FACTOR = 2.3548200450309493

    # ==================== INTERNE HILFSMETHODEN ====================

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        """Konvertiert ein Bild (2D oder RGB) zu einem 2D-Graubild (float32)."""
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 3:
            return np.mean(img, axis=2, dtype=np.float32)
        return img

    @staticmethod
    def _map_channels(image: np.ndarray,
                      func: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Wendet eine Kanal-Funktion an: bei 2D-Bildern direkt, bei RGB-Bildern
        pro Kanal. Rueckgabe ist immer float32 mit der Form der Eingabe.
        """
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 3:
            out = [np.asarray(func(np.ascontiguousarray(img[:, :, c])), dtype=np.float32)
                   for c in range(img.shape[2])]
            return np.stack(out, axis=2).astype(np.float32)
        return np.asarray(func(np.ascontiguousarray(img)), dtype=np.float32)

    @staticmethod
    def _large_median_blur(img: np.ndarray, k: int) -> np.ndarray:
        """
        Median-Filter für große Kernel auf float-Bildern.
        OpenCV medianBlur unterstützt float32 nur bis k=5,
        daher: Downscale -> kleiner Median -> Upscale.
        """
        if k <= 5:
            return cv2.medianBlur(img, k)

        h, w = img.shape[:2]
        factor = max(1, k // 5)
        small_h = max(1, h // factor)
        small_w = max(1, w // factor)

        small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small = cv2.medianBlur(small, 5)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _estimate_background(gray: np.ndarray, box_size: int) -> np.ndarray:
        """Schätzt den großflächigen Hintergrund über einen großen Median-Filter."""
        h, w = gray.shape[:2]
        k = max(3, int(box_size) | 1)
        k = min(k, max(3, min(h, w) // 2 * 2 - 1))
        return AstroTools._large_median_blur(gray, k)

    @staticmethod
    def _sigma_clip_mask(data: np.ndarray, sigma: float) -> np.ndarray:
        """
        Bool-Maske (True = gueltig) nach iterativem Sigma-Clipping.
        Nutzt astropy.stats.sigma_clip, Fallback auf Median/Std.
        """
        if ASTROPY_AVAILABLE:
            try:
                clipped = sigma_clip(data, sigma=float(sigma), masked=True, maxiters=5)
                return ~np.ma.getmaskarray(clipped)
            except Exception:
                pass
        median = float(np.median(data))
        std = float(np.std(data)) + 1e-12
        return np.abs(data - median) < float(sigma) * std

    @staticmethod
    def _second_moment_fwhm(gray: np.ndarray, x: float, y: float,
                            radius: float) -> float:
        """
        FWHM über die Second-Moment-Methode in einem Fenster um (x, y).
        Der lokale Hintergrund wird als Median des Fensterrandes geschätzt.
        Rueckgabe: FWHM in Pixeln oder NaN bei zu wenig Signal.
        """
        h, w = gray.shape
        r = int(max(3, round(radius)))
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - r), min(w, xi + r + 1)
        y0, y1 = max(0, yi - r), min(h, yi + r + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return float('nan')

        cut = gray[y0:y1, x0:x1].astype(np.float64)
        border = np.concatenate([cut[0, :], cut[-1, :], cut[:, 0], cut[:, -1]])
        bg = float(np.median(border))
        # Rausch-Schaetzung aus dem Fensterrand (robust ueber MAD); wird als
        # Schwelle abgezogen, damit Rausch-Pixel das Second Moment nicht
        # aufblaehen
        mad = float(np.median(np.abs(border - bg)))
        noise = 1.4826 * mad
        weights = np.clip(cut - bg - noise, 0.0, None)
        total = float(weights.sum())
        if total <= 1e-12:
            # Fallback ohne Rauschschwelle
            weights = np.clip(cut - bg, 0.0, None)
            total = float(weights.sum())
            if total <= 1e-12:
                return float('nan')

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx.astype(np.float64) - float(x)
        dy = yy.astype(np.float64) - float(y)
        var_x = float((weights * dx * dx).sum() / total)
        var_y = float((weights * dy * dy).sum() / total)
        sigma = math.sqrt(max(0.5 * (var_x + var_y), 0.0))
        if sigma <= 1e-6:
            return float('nan')
        return AstroTools.FWHM_FACTOR * sigma

    @staticmethod
    def _fwhm_at_positions(gray: np.ndarray,
                           xs: np.ndarray,
                           ys: np.ndarray,
                           guess: float) -> np.ndarray:
        """Misst den FWHM an allen Positionen (Second-Moment), fuellt Luecken."""
        radius = max(6.0, 3.0 * max(float(guess), 1.0))
        values = np.full(len(xs), np.nan, dtype=np.float32)
        for i in range(len(xs)):
            values[i] = AstroTools._second_moment_fwhm(
                gray, float(xs[i]), float(ys[i]), radius
            )
        valid = np.isfinite(values) & (values > 0)
        if valid.any():
            values[~valid] = float(np.median(values[valid]))
        else:
            values[:] = float(guess)
        return values.astype(np.float32)

    @staticmethod
    def _empty_stars() -> Dict[str, np.ndarray]:
        """Leeres Sterne-Dict mit den Schlüsseln 'x', 'y', 'flux', 'fwhm'."""
        empty = np.array([], dtype=np.float32)
        return {'x': empty.copy(), 'y': empty.copy(),
                'flux': empty.copy(), 'fwhm': empty.copy()}

    # ==================== STERN-ERKENNUNG ====================

    @staticmethod
    def detect_stars(image: np.ndarray,
                     fwhm: float = 3.0,
                     threshold_sigma: float = 5.0,
                     max_stars: int = 200) -> Dict[str, np.ndarray]:
        """
        Erkennt Sterne im Bild (DAOStarFinder auf hintergrundsubtrahiertem
        Graubild; Fallback auf einfache Peak-Detektion).

        Args:
            image: Eingangsbild (2D oder RGB)
            fwhm: Erwartete Stern-FWHM in Pixeln
            threshold_sigma: Schwellenwert in Sigma über dem Hintergrund
            max_stars: Maximale Anzahl zurückgegebener Sterne (hellste zuerst)

        Returns:
            Dict mit 'x', 'y', 'flux', 'fwhm' (numpy-Arrays)
        """
        gray = AstroTools._to_gray(image)
        gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)

        # Großflächigen Hintergrund schätzen und subtrahieren
        box = max(15, int(round(float(fwhm) * 8)) | 1)
        background = AstroTools._estimate_background(gray, box)
        sub = gray - background

        # Schwellenwert über sigma-geclippte Statistik
        if ASTROPY_AVAILABLE:
            try:
                _, median, std = sigma_clipped_stats(sub, sigma=3.0)
                median, std = float(median), float(std)
            except Exception:
                median, std = float(np.median(sub)), float(np.std(sub))
        else:
            median, std = float(np.median(sub)), float(np.std(sub))
        std = max(std, 1e-10)
        threshold = median + float(threshold_sigma) * std

        if PHOTUTILS_AVAILABLE:
            try:
                finder = DAOStarFinder(
                    threshold=threshold,
                    fwhm=float(fwhm),
                    sharpness_range=(0.0, 1.5),
                    roundness_range=(-1.5, 1.5),
                )
                data = np.asarray(sub, dtype=np.float64)
                if hasattr(finder, 'find_stars'):
                    table = finder.find_stars(data)
                else:
                    table = finder(data)

                if table is not None and len(table) > 0:
                    flux_all = np.asarray(table['flux'], dtype=np.float64)
                    order = np.argsort(flux_all)[::-1][:int(max_stars)]
                    xs = np.asarray(table['x_centroid'][order], dtype=np.float32)
                    ys = np.asarray(table['y_centroid'][order], dtype=np.float32)
                    flux = np.asarray(table['flux'][order], dtype=np.float32)
                    fwhm_arr = AstroTools._fwhm_at_positions(gray, xs, ys, float(fwhm))
                    return {'x': xs, 'y': ys, 'flux': flux, 'fwhm': fwhm_arr}
            except Exception:
                pass  # Fallback auf Peak-Detektion

        # Fallback: einfache Peak-Detektion
        return AstroTools._detect_stars_fallback(sub, gray, threshold,
                                                 float(fwhm), int(max_stars))

    @staticmethod
    def _detect_stars_fallback(sub: np.ndarray,
                               gray: np.ndarray,
                               threshold: float,
                               fwhm: float,
                               max_stars: int) -> Dict[str, np.ndarray]:
        """Einfache Peak-Detektion: lokale Maxima über dem Schwellenwert."""
        k = max(3, int(round(fwhm)) | 1)
        local_max = cv2.dilate(sub, np.ones((k, k), dtype=np.float32))
        peaks = (sub >= local_max) & (sub > threshold)
        ys, xs = np.nonzero(peaks)
        if len(xs) == 0:
            return AstroTools._empty_stars()

        flux = sub[ys, xs].astype(np.float32)
        order = np.argsort(flux)[::-1][:max_stars]
        xs = xs[order]
        ys = ys[order]
        flux = flux[order]

        # Schwerpunkt-Verfeinerung in einem kleinen Fenster
        r = max(2, int(round(fwhm)))
        h, w = sub.shape
        ref_x = np.zeros(len(xs), dtype=np.float32)
        ref_y = np.zeros(len(ys), dtype=np.float32)
        for i in range(len(xs)):
            x0, y0 = int(xs[i]), int(ys[i])
            xa, xb = max(0, x0 - r), min(w, x0 + r + 1)
            ya, yb = max(0, y0 - r), min(h, y0 + r + 1)
            cut = sub[ya:yb, xa:xb].astype(np.float64)
            weights = np.clip(cut - float(cut.min()), 0.0, None)
            total = float(weights.sum())
            if total > 1e-12:
                yy, xx = np.mgrid[ya:yb, xa:xb]
                ref_x[i] = float((weights * xx).sum() / total)
                ref_y[i] = float((weights * yy).sum() / total)
            else:
                ref_x[i] = float(x0)
                ref_y[i] = float(y0)

        fwhm_arr = AstroTools._fwhm_at_positions(gray, ref_x, ref_y, fwhm)
        return {'x': ref_x, 'y': ref_y,
                'flux': flux.astype(np.float32), 'fwhm': fwhm_arr}

    @staticmethod
    def measure_fwhm(image: np.ndarray,
                     stars: Optional[Dict[str, np.ndarray]] = None) -> float:
        """
        Misst den medianen FWHM (in Pixeln) über die Second-Moment-Methode
        an den Sternpositionen. Wenn stars None ist, werden Sterne selbst
        detektiert.

        Args:
            image: Eingangsbild (2D oder RGB)
            stars: Optionales Dict mit 'x'/'y' (z. B. aus detect_stars)

        Returns:
            Medianer FWHM in Pixeln (0.0 wenn keine Sterne gefunden)
        """
        gray = AstroTools._to_gray(image)
        gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)

        if stars is None:
            stars = AstroTools.detect_stars(gray)

        xs = np.atleast_1d(np.asarray(stars.get('x', []), dtype=np.float64))
        ys = np.atleast_1d(np.asarray(stars.get('y', []), dtype=np.float64))
        if xs.size == 0:
            return 0.0

        guess = 3.0
        if 'fwhm' in stars:
            f = np.asarray(stars['fwhm'], dtype=np.float64).ravel()
            f = f[np.isfinite(f) & (f > 0)]
            if f.size > 0:
                guess = float(np.median(f))

        radius = max(6.0, 3.0 * max(guess, 1.0))
        values = []
        for x, y in zip(xs, ys):
            v = AstroTools._second_moment_fwhm(gray, float(x), float(y), radius)
            if np.isfinite(v) and v > 0:
                values.append(v)

        if not values:
            return 0.0
        return float(np.median(values))

    # ==================== STERN-MASKE / ENTFERNUNG ====================

    @staticmethod
    def star_mask(image: np.ndarray,
                  stars: Optional[Dict[str, np.ndarray]] = None,
                  radius: float = 10.0,
                  softness: float = 2.0) -> np.ndarray:
        """
        Erzeugt eine weiche Maske (float32, 0..1, 1 = Stern) um die
        Sternpositionen. Pro Stern: plateau-artiger Kern (Radius `softness`)
        mit Gauß-Abfall (Sigma = radius / 2).

        Args:
            image: Eingangsbild (2D oder RGB), bestimmt die Maskenform
            stars: Optionales Dict mit 'x'/'y'; bei None wird detektiert
            radius: Radius der Stern-Blobs in Pixeln
            softness: Radius des vollen Kerns vor dem Gauß-Abfall

        Returns:
            2D-Maske (H, W) float32, Werte 0..1
        """
        img = np.asarray(image, dtype=np.float32)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)

        if stars is None:
            stars = AstroTools.detect_stars(img)

        xs = np.atleast_1d(np.asarray(stars.get('x', []), dtype=np.float64))
        ys = np.atleast_1d(np.asarray(stars.get('y', []), dtype=np.float64))
        # NaN/inf-Koordinaten (kann DAOStarFinder liefern) herausfiltern,
        # sonst wuerde int(math.floor(NaN)) die gesamte Pipeline abwuergen
        finite = np.isfinite(xs) & np.isfinite(ys)
        xs = xs[finite]
        ys = ys[finite]
        if xs.size == 0:
            return mask

        sigma = max(float(radius), 1.0) / 2.0
        core = max(float(softness), 0.0)
        reach = core + 3.0 * sigma

        for x, y in zip(xs, ys):
            x0 = max(0, int(math.floor(x - reach)) - 1)
            x1 = min(w, int(math.ceil(x + reach)) + 2)
            y0 = max(0, int(math.floor(y - reach)) - 1)
            y1 = min(h, int(math.ceil(y + reach)) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - float(x)) ** 2 + (yy - float(y)) ** 2)
            d_eff = np.maximum(d - core, 0.0)
            m = np.exp(-0.5 * (d_eff / sigma) ** 2).astype(np.float32)
            region = mask[y0:y1, x0:x1]
            np.maximum(region, m, out=region)

        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def remove_stars(image: np.ndarray,
                     mask: Optional[np.ndarray] = None,
                     inpaint_radius: int = 4) -> np.ndarray:
        """
        Entfernt Sterne per cv2.inpaint (TELEA) pro Kanal auf den
        Maskenbereichen > 0.5.

        Args:
            image: Eingangsbild (2D oder RGB)
            mask: Optionale Stern-Maske (0..1); bei None wird eine erzeugt
            inpaint_radius: Inpaint-Radius in Pixeln

        Returns:
            Bild ohne Sterne (float32, gleiche Skala wie Eingabe)
        """
        img = np.asarray(image, dtype=np.float32)

        if mask is None:
            mask = AstroTools.star_mask(img)

        binary = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.uint8) * 255
        if binary.shape != img.shape[:2]:
            binary = cv2.resize(binary, (img.shape[1], img.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
        if not np.any(binary):
            return img.copy()

        def _inpaint_channel(ch: np.ndarray) -> np.ndarray:
            lo = float(ch.min())
            hi = float(ch.max())
            if hi - lo < 1e-12:
                return ch.copy()
            u16 = np.clip((ch - lo) / (hi - lo) * 65535.0, 0, 65535).astype(np.uint16)
            filled = cv2.inpaint(np.ascontiguousarray(u16), binary,
                                 max(1, int(inpaint_radius)), cv2.INPAINT_TELEA)
            return filled.astype(np.float32) / 65535.0 * (hi - lo) + lo

        return AstroTools._map_channels(img, _inpaint_channel)

    @staticmethod
    def reduce_stars(image: np.ndarray,
                     amount: float = 0.5,
                     mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reduziert Sterne: Blende zwischen Original und sternentfernter
        Version, gewichtet mit der Maske (amount 0..1).

        Args:
            image: Eingangsbild (2D oder RGB)
            amount: Stärke der Reduktion (0 = Original, 1 = voll entfernt)
            mask: Optionale Stern-Maske (0..1); bei None wird eine erzeugt

        Returns:
            Bild mit reduzierten Sternen (float32)
        """
        img = np.asarray(image, dtype=np.float32)

        if mask is None:
            mask = AstroTools.star_mask(img)

        m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_LINEAR)

        removed = AstroTools.remove_stars(img, mask=m)
        blend = float(np.clip(amount, 0.0, 1.0)) * m
        if img.ndim == 3:
            blend = blend[:, :, None]

        result = img + (removed - img) * blend
        return result.astype(np.float32)

    # ==================== Gradienten ====================

    @staticmethod
    def _polynomial_background(ch: np.ndarray, degree: int, scale: int) -> np.ndarray:
        """
        Robuster 2D-Polynomfit (Grad `degree`) mit iterativem Sigma-Clipping
        auf herunterskaliertem Bild; Auswertung auf voller Auflösung.
        """
        h, w = ch.shape
        degree = max(0, int(degree))

        # Herunterskalieren für den Fit
        factor = max(1, int(min(h, w) // 64))
        if factor > 1:
            sw = max(4, w // factor)
            sh = max(4, h // factor)
            small = cv2.resize(ch, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small = ch
            sh, sw = h, w

        # Normierte Koordinaten [-1, 1]
        xs = np.linspace(-1.0, 1.0, sw)
        ys = np.linspace(-1.0, 1.0, sh)
        XX, YY = np.meshgrid(xs, ys)
        terms = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
        A = np.stack([(XX ** i) * (YY ** j) for (i, j) in terms], axis=-1)
        A = A.reshape(-1, len(terms))
        z = small.ravel().astype(np.float64)

        # Iteratives Sigma-Clipping
        fit_mask = np.ones(z.shape, dtype=bool)
        coeffs = np.zeros(len(terms), dtype=np.float64)
        for _ in range(5):
            if int(fit_mask.sum()) < len(terms) + 2:
                break
            coeffs, *_ = np.linalg.lstsq(A[fit_mask], z[fit_mask], rcond=None)
            resid = z - A @ coeffs
            new_mask = AstroTools._sigma_clip_mask(resid, 3.0)
            if int(new_mask.sum()) < len(terms) + 2:
                break
            if np.array_equal(new_mask, fit_mask):
                break
            fit_mask = new_mask

        # Finaler Fit mit der letzten Maske
        if int(fit_mask.sum()) >= len(terms):
            coeffs, *_ = np.linalg.lstsq(A[fit_mask], z[fit_mask], rcond=None)

        # Auf volle Auflösung auswerten (separabel, speicherschonend)
        xf = np.linspace(-1.0, 1.0, w)
        yf = np.linspace(-1.0, 1.0, h)
        bg = np.zeros((h, w), dtype=np.float64)
        for c, (i, j) in zip(coeffs, terms):
            bg += c * np.outer(yf ** j, xf ** i)
        return bg.astype(np.float32)

    @staticmethod
    def extract_gradient(image: np.ndarray,
                         scale: int = 50,
                         method: str = 'median',
                         degree: int = 3) -> np.ndarray:
        """
        Extrahiert den großflächigen Hintergrund (Gradienten, Light Pollution).

        Args:
            image: Eingangsbild (2D oder RGB)
            scale: Größe der Hintergrund-Struktur in Pixeln
            method: 'median', 'gaussian' oder 'polynomial'
            degree: Polynomgrad bei method='polynomial'

        Returns:
            Hintergrundbild (float32, gleiche Form wie Eingabe)
        """
        img = np.asarray(image, dtype=np.float32)
        method = str(method).lower()
        if method not in {'median', 'gaussian', 'polynomial'}:
            raise ValueError(f"Unbekannte Methode: {method}")

        def _channel(ch: np.ndarray) -> np.ndarray:
            h, w = ch.shape
            if method == 'gaussian':
                k = max(3, int(scale) | 1)
                k = min(k, max(3, min(h, w) // 2 * 2 - 1))
                return cv2.GaussianBlur(ch, (k, k), 0)
            elif method == 'median':
                return AstroTools._estimate_background(ch, int(scale))
            else:
                return AstroTools._polynomial_background(ch, int(degree), int(scale))

        return AstroTools._map_channels(img, _channel)

    @staticmethod
    def remove_gradient(image: np.ndarray,
                        scale: int = 50,
                        method: str = 'median',
                        degree: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """
        Subtrahiert den großflächigen Hintergrund (Niveau bleibt erhalten).

        Args:
            image: Eingangsbild (2D oder RGB)
            scale: Größe der Hintergrund-Struktur in Pixeln
            method: 'median', 'gaussian' oder 'polynomial'
            degree: Polynomgrad bei method='polynomial'

        Returns:
            Tuple (korrigiertes Bild, Hintergrund)
        """
        img = np.asarray(image, dtype=np.float32)
        background = AstroTools.extract_gradient(img, scale=scale,
                                                 method=method, degree=degree)
        target = float(np.median(background))
        corrected = img - background + target
        return (np.clip(corrected, 0.0, None).astype(np.float32),
                background.astype(np.float32))

    # ==================== ENTRAUSCHUNG ====================

    @staticmethod
    def denoise_nlm(image: np.ndarray, strength: float = 10.0) -> np.ndarray:
        """
        Non-Local-Means-Entrauschung via cv2.fastNlMeansDenoising.
        Intern auf uint16 skaliert (Fallback auf uint8, wenn der
        OpenCV-Build kein uint16 unterstuetzt), pro Kanal; Rueckgabe
        float32 in der gleichen Skala wie die Eingabe. `strength` ist in
        8-bit-Einheiten bezogen auf den Wertebereich 0..1 angegeben
        (bei Bildern mit anderem Wertebereich wird robust ueber
        Perzentile normiert).

        Args:
            image: Eingangsbild (2D oder RGB)
            strength: Filterstärke (8-bit-Einheiten, typisch 3..15)

        Returns:
            Entrauschtes Bild (float32, gleiche Skala wie Eingabe)
        """
        img = np.asarray(image, dtype=np.float32)
        hi = float(img.max())
        if hi <= 1.5:
            # 0..1-Bilder: feste Skala, damit die Strength sinnvoll bleibt
            lo, scale_hi = 0.0, 1.0
        else:
            # Beliebige Skala (z. B. ADU): robust ueber Perzentile normieren
            lo = float(np.percentile(img, 0.1))
            scale_hi = float(np.percentile(img, 99.9))
        if scale_hi - lo < 1e-12:
            return img.copy()

        h_param = max(float(strength), 0.0) * (65535.0 / 255.0)
        if h_param <= 0.0:
            return img.copy()

        # Manche OpenCV-Builds (z. B. 5.x) unterstuetzen fastNlMeansDenoising
        # nur fuer uint8 -> dann auf uint8 skalieren (Strength in 8-bit-
        # Einheiten bleibt so in beiden Faellen gleich betekenisvoll)
        depth16 = True
        try:
            cv2.fastNlMeansDenoising(np.zeros((8, 8), dtype=np.uint16), None, 1.0, 7, 21)
        except cv2.error:
            depth16 = False

        def _denoise(ch: np.ndarray) -> np.ndarray:
            norm = np.clip((ch - lo) / (scale_hi - lo), 0.0, 1.0)
            if depth16:
                u16 = (norm * 65535.0).astype(np.uint16)
                out = cv2.fastNlMeansDenoising(np.ascontiguousarray(u16), None,
                                               float(h_param), 7, 21)
                return out.astype(np.float32) / 65535.0 * (scale_hi - lo) + lo
            u8 = (norm * 255.0).astype(np.uint8)
            out = cv2.fastNlMeansDenoising(np.ascontiguousarray(u8), None,
                                           max(float(strength), 0.0), 7, 21)
            return out.astype(np.float32) / 255.0 * (scale_hi - lo) + lo

        return AstroTools._map_channels(img, _denoise)

    @staticmethod
    def denoise_bilateral(image: np.ndarray,
                          diameter: int = 5,
                          sigma_color: float = 0.1,
                          sigma_space: float = 5.0) -> np.ndarray:
        """
        Bilateraler Filter via cv2.bilateralFilter, pro Kanal (float32).

        Args:
            image: Eingangsbild (2D oder RGB)
            diameter: Filterdurchmesser in Pixeln
            sigma_color: Farbsigma (in Bild-Einheiten)
            sigma_space: Orts-Sigma in Pixeln

        Returns:
            Gefiltertes Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)

        def _filter(ch: np.ndarray) -> np.ndarray:
            return cv2.bilateralFilter(ch, max(1, int(diameter)),
                                       float(sigma_color), float(sigma_space))

        return AstroTools._map_channels(img, _filter)

    @staticmethod
    def denoise_multiscale(image: np.ndarray,
                           scales: Sequence[float] = (2, 4, 8, 16),
                           amounts: Sequence[float] = (0.5, 0.3, 0.2, 0.1)) -> np.ndarray:
        """
        Wavelet-ähnliche Rauschreduktion über eine Gauß-Pyramide:
        Detail-Ebenen d_i = blur_i - blur_{i+1} werden mit (1 - amount_i)
        gedämpft und rekonstruiert.

        Args:
            image: Eingangsbild (2D oder RGB)
            scales: Gauß-Sigmas der Pyramiden-Ebenen
            amounts: Dämpfungsfaktoren pro Detail-Ebene (0..1)

        Returns:
            Entrauschtes Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)
        scales = tuple(float(s) for s in scales)
        amounts = tuple(float(a) for a in amounts)
        n = min(len(scales), len(amounts))
        if n == 0:
            return img.copy()

        def _pyramid(ch: np.ndarray) -> np.ndarray:
            blurs = [ch]
            for s in scales[:n]:
                blurs.append(cv2.GaussianBlur(ch, (0, 0), sigmaX=s, sigmaY=s))
            # Rekonstruktion: basis + gedaempfte Detail-Ebenen
            result = blurs[n].copy()
            for i in range(n):
                detail = blurs[i] - blurs[i + 1]
                result += (1.0 - amounts[i]) * detail
            return result

        return AstroTools._map_channels(img, _pyramid)

    # ==================== DEKONVOLUTION / SCHÄRFUNG ====================

    @staticmethod
    def deconvolve_rl(image: np.ndarray,
                      psf_sigma: float = 2.0,
                      iterations: int = 10,
                      psf: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Richardson-Lucy-Dekonvolution via skimage.restoration.richardson_lucy
        mit Gauß-PSF (oder empirischer PSF, falls uebergeben), pro Kanal.
        Negative Werte werden vorher auf einen kleinen positiven Offset
        verschoben und danach zurückskaliert.

        Args:
            image: Eingangsbild (2D oder RGB)
            psf_sigma: Sigma der Gauß-PSF in Pixeln (nur wenn psf=None)
            iterations: Anzahl der RL-Iterationen
            psf: Optionale empirische PSF (2D, wird auf Summe 1 normiert);
                 z. B. aus estimate_psf(). Bei None wird eine Gauß-PSF
                 mit psf_sigma erzeugt.

        Returns:
            Dekonvolviertes Bild (float32)
        """
        if not SKIMAGE_AVAILABLE:
            raise ImportError("scikit-image ist nicht installiert.")

        img = np.asarray(image, dtype=np.float32)
        psf_sigma = max(float(psf_sigma), 0.3)

        if psf is not None:
            psf_arr = np.clip(np.asarray(psf, dtype=np.float64), 0.0, None)
            total = float(psf_arr.sum())
            psf = psf_arr / total if total > 1e-12 else None

        if psf is None:
            size = max(3, int(math.ceil(psf_sigma * 6.0)) | 1)
            ax = np.arange(size, dtype=np.float64) - size // 2
            XX, YY = np.meshgrid(ax, ax)
            psf = np.exp(-(XX ** 2 + YY ** 2) / (2.0 * psf_sigma ** 2))
            psf /= psf.sum()

        def _deconvolve(ch: np.ndarray) -> np.ndarray:
            work = ch.astype(np.float64)
            offset = 0.0
            mn = float(work.min())
            if mn <= 0.0:
                ptp = float(work.max()) - mn
                offset = -mn + max(1e-6, 1e-6 * ptp)
                work = work + offset
            out = richardson_lucy(work, psf,
                                  num_iter=max(1, int(iterations)), clip=True)
            out = out - offset
            return out.astype(np.float32)

        return AstroTools._map_channels(img, _deconvolve)

    @staticmethod
    def estimate_psf(image: np.ndarray,
                     fwhm: float = 3.0,
                     max_stars: int = 40,
                     stamp_radius: Optional[float] = None) -> np.ndarray:
        """
        Schaetzt die PSF empirisch aus den hellsten, moeglichst isolierten
        Sternen des Bildes: Stern-Stempel werden hintergrundsubtrahiert,
        auf Summe 1 normiert und median-kombiniert.

        Args:
            image: Eingangsbild (2D oder RGB)
            fwhm: Erwarteter Stern-FWHM in Pixeln (fuer Detektion/Stempelgroesse)
            max_stars: Maximale Anzahl kombinierter Stern-Stempel
            stamp_radius: Halbe Stempel-Kantenlaenge in px
                          (Default: 2.5 * fwhm)

        Returns:
            2D float64 PSF mit Summe 1 (ungerade Kantenlaenge).
            Fallback bei zu wenigen Sternen: Gauß-PSF aus fwhm.
        """
        gray = AstroTools._to_gray(image)
        gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)

        def _gauss_fallback() -> np.ndarray:
            sigma = max(float(fwhm) / 2.355, 0.3)
            size = max(3, int(math.ceil(sigma * 6.0)) | 1)
            ax = np.arange(size, dtype=np.float64) - size // 2
            XX, YY = np.meshgrid(ax, ax)
            g = np.exp(-(XX ** 2 + YY ** 2) / (2.0 * sigma ** 2))
            return g / g.sum()

        if stamp_radius is None:
            stamp_radius = max(4.0, float(fwhm) * 2.5)
        r = int(math.ceil(stamp_radius))
        h, w = gray.shape
        if h < 2 * r + 3 or w < 2 * r + 3:
            return _gauss_fallback()

        stars = AstroTools.detect_stars(gray, fwhm=float(fwhm),
                                        max_stars=max_stars * 4)
        xs, ys, flux = stars['x'], stars['y'], stars['flux']
        if len(xs) == 0:
            return _gauss_fallback()

        order = np.argsort(flux)[::-1]
        stamps = []
        chosen: List[Tuple[float, float]] = []
        for idx in order:
            x, y = float(xs[idx]), float(ys[idx])
            xi, yi = int(round(x)), int(round(y))
            if xi - r < 0 or yi - r < 0 or xi + r >= w or yi + r >= h:
                continue
            # Isolation: kein anderer Stern im Stempelbereich
            if any(abs(cx - x) < 2 * r + 2 and abs(cy - y) < 2 * r + 2
                   for cx, cy in chosen):
                continue
            stamp = gray[yi - r:yi + r + 1, xi - r:xi + r + 1].astype(np.float64)
            border = np.concatenate([stamp[0, :], stamp[-1, :],
                                     stamp[:, 0], stamp[:, -1]])
            stamp = np.clip(stamp - float(np.median(border)), 0.0, None)
            s = float(stamp.sum())
            if s <= 1e-12:
                continue
            stamps.append(stamp / s)
            chosen.append((x, y))
            if len(stamps) >= int(max_stars):
                break

        if not stamps:
            return _gauss_fallback()

        psf = np.median(np.stack(stamps), axis=0)
        psf = np.clip(psf, 0.0, None)
        total = float(psf.sum())
        if total <= 1e-12:
            return _gauss_fallback()
        return psf / total

    @staticmethod
    def unsharp_mask(image: np.ndarray,
                     radius: float = 2.0,
                     amount: float = 1.0,
                     protect_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Unsharp Mask: image + amount * (image - gaussian_blur(image, radius)).
        Wenn protect_mask übergeben wird, wird der Effekt mit (1 - mask)
        abgeschwächt.

        Args:
            image: Eingangsbild (2D oder RGB)
            radius: Gauß-Radius in Pixeln
            amount: Stärke des Schaerfe-Effekts
            protect_mask: Optionale Schutzmaske (0..1, 1 = schuetzen)

        Returns:
            Geschärftes Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)
        radius = max(float(radius), 0.1)
        amount = float(amount)

        def _sharpen(ch: np.ndarray) -> np.ndarray:
            blur = cv2.GaussianBlur(ch, (0, 0), sigmaX=radius, sigmaY=radius)
            return ch + amount * (ch - blur)

        sharp = AstroTools._map_channels(img, _sharpen)

        if protect_mask is not None:
            m = np.clip(np.asarray(protect_mask, dtype=np.float32), 0.0, 1.0)
            if m.shape != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
            if img.ndim == 3:
                m = m[:, :, None]
            sharp = img + (sharp - img) * (1.0 - m)

        return sharp.astype(np.float32)

    # ==================== TONWERT / STRETCHING ====================

    @staticmethod
    def clahe(image: np.ndarray,
              clip_limit: float = 2.0,
              tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        CLAHE (Contrast Limited Adaptive Histogram Equalization) via
        cv2.createCLAHE; intern auf uint16 skaliert. Bei RGB wird nur der
        L-Kanal in LAB bearbeitet (Farbschutz), bei 2D direkt.

        Args:
            image: Eingangsbild (2D oder RGB)
            clip_limit: Clip-Limit für den Kontrast
            tile_grid: Kachelgroesse (Spalten, Zeilen)

        Returns:
            Kontrastverstärktes Bild (float32, gleiche Skala wie Eingabe)
        """
        img = np.asarray(image, dtype=np.float32)
        grid = (max(1, int(tile_grid[0])), max(1, int(tile_grid[1])))
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid)

        lo = float(img.min())
        hi = float(img.max())
        if hi - lo < 1e-12:
            return img.copy()

        if img.ndim == 3 and img.shape[2] == 3:
            # Farbschutz: nur L-Kanal in LAB bearbeiten
            norm = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
            lab = cv2.cvtColor(np.ascontiguousarray(norm), cv2.COLOR_RGB2LAB)
            L = lab[:, :, 0]
            u16 = np.clip(L / 100.0 * 65535.0, 0, 65535).astype(np.uint16)
            L2 = clahe.apply(np.ascontiguousarray(u16)).astype(np.float32)
            lab[:, :, 0] = L2 / 65535.0 * 100.0
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            out = np.clip(out, 0.0, 1.0) * (hi - lo) + lo
            return out.astype(np.float32)

        def _clahe_channel(ch: np.ndarray) -> np.ndarray:
            u16 = np.clip((ch - lo) / (hi - lo) * 65535.0, 0, 65535).astype(np.uint16)
            out = clahe.apply(np.ascontiguousarray(u16))
            return out.astype(np.float32) / 65535.0 * (hi - lo) + lo

        return AstroTools._map_channels(img, _clahe_channel)

    @staticmethod
    def curves(image: np.ndarray,
               points: Sequence[Tuple[float, float]]) -> np.ndarray:
        """
        Freiform-Kurve: points = Liste von (x, y) in 0..1. Die Endpunkte
        (0, 0) und (1, 1) werden ergänzt, die Stützstellen sortiert und
        per np.interp pro Kanal angewendet.

        Args:
            image: Eingangsbild (2D oder RGB)
            points: Liste von (x, y)-Stuetzstellen in 0..1

        Returns:
            Korrigiertes Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)

        pts = [(0.0, 0.0)]
        pts += [(float(x), float(y)) for x, y in points]
        pts += [(1.0, 1.0)]
        pts.sort(key=lambda p: p[0])

        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)

        # Doppelte x-Werte zusammenfassen (Mittelwert der y-Werte)
        ux = np.unique(xs)
        if len(ux) < len(xs):
            uy = np.array([ys[xs == x].mean() for x in ux], dtype=np.float64)
        else:
            uy = ys

        def _apply(ch: np.ndarray) -> np.ndarray:
            return np.interp(ch, ux, uy).astype(np.float32)

        return AstroTools._map_channels(img, _apply)

    @staticmethod
    def histogram_stretch(image: np.ndarray,
                          black: float = 0.0,
                          mid: float = 0.5,
                          white: float = 1.0) -> np.ndarray:
        """
        Histogram-Transformation à la PixInsight: linearer Stretch zwischen
        Schwarz- und Weißpunkt, Mittelton über Gamma so verschoben, dass
        'mid' auf 0.5 landet (gamma = log(0.5) / log(mid_norm), geclippt
        auf 0.2..5).

        Args:
            image: Eingangsbild (2D oder RGB)
            black: Schwarzpunkt
            mid: Mittelton-Punkt (wird auf 0.5 abgebildet)
            white: Weißpunkt

        Returns:
            Gestretchtes Bild (float32, 0..1)
        """
        img = np.asarray(image, dtype=np.float32)
        b = float(black)
        w = float(white)
        if w <= b:
            w = b + 1e-6

        x = np.clip((img - b) / (w - b), 0.0, 1.0)

        mid_norm = (float(mid) - b) / (w - b)
        if 0.0 < mid_norm < 1.0:
            gamma = math.log(0.5) / math.log(mid_norm)
            gamma = float(np.clip(gamma, 0.2, 5.0))
            x = np.power(x, gamma)

        return np.clip(x, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def arcsinh_stretch(image: np.ndarray,
                        black: float = 0.0,
                        factor: float = 10.0,
                        white: Optional[float] = None) -> np.ndarray:
        """
        Arcsinh-Stretch: x = clip(img - black, 0);
        y = arcsinh(xn * factor) / arcsinh(factor) mit xn normiert auf
        (white - black) wenn white gesetzt, sonst auf das Kanalmaximum
        (Ergebnis liegt damit garantiert in 0..1).

        Args:
            image: Eingangsbild (2D oder RGB)
            black: Schwarzpunkt
            factor: Stretch-Faktor (hoeher = staerker)
            white: Optionaler Weißpunkt fuer die Normierung
                   (None = Kanalmaximum)

        Returns:
            Gestretchtes Bild (float32, 0..1)
        """
        img = np.asarray(image, dtype=np.float32)
        f = max(float(factor), 1e-6)
        x = np.clip(img - float(black), 0.0, None)

        if white is not None:
            denom = max(float(white) - float(black), 1e-10)
            xn = x / denom
            y = np.arcsinh(xn * f) / np.arcsinh(f)
        else:
            # Ohne expliziten Weisspunkt: pro Kanal auf Kanalmaximum
            # normieren, damit das Ergebnis garantiert in 0..1 liegt
            if x.ndim == 3:
                y = np.empty_like(x)
                for c in range(x.shape[2]):
                    ch = x[:, :, c]
                    denom = max(float(ch.max()), 1e-10)
                    y[:, :, c] = np.arcsinh((ch / denom) * f) / np.arcsinh(f)
            else:
                denom = max(float(x.max()), 1e-10)
                y = np.arcsinh((x / denom) * f) / np.arcsinh(f)

        return np.clip(y, 0.0, 1.0).astype(np.float32)

    # ==================== STATISTIK / HISTOGRAMM ====================

    @staticmethod
    def sigma_clip_stats(image: np.ndarray,
                         sigma: float = 3.0) -> Dict[str, float]:
        """
        Robuste Bildstatistik via astropy.stats.sigma_clipped_stats
        (bei RGB auf dem gemittelten Graubild).

        Args:
            image: Eingangsbild (2D oder RGB)
            sigma: Sigma-Faktor fuer das Clipping

        Returns:
            Dict mit 'mean', 'median', 'std', 'min', 'max'
        """
        data = AstroTools._to_gray(image).astype(np.float64)
        data = data[np.isfinite(data)]
        if data.size == 0:
            return {'mean': 0.0, 'median': 0.0, 'std': 0.0,
                    'min': 0.0, 'max': 0.0}

        if ASTROPY_AVAILABLE:
            try:
                mean, median, std = sigma_clipped_stats(data, sigma=float(sigma))
                clipped = sigma_clip(data, sigma=float(sigma), masked=True, maxiters=5)
                valid = data[~np.ma.getmaskarray(clipped)]
                if valid.size == 0:
                    valid = data
                return {
                    'mean': float(mean),
                    'median': float(median),
                    'std': float(std),
                    'min': float(valid.min()),
                    'max': float(valid.max()),
                }
            except Exception:
                pass

        # Fallback ohne astropy
        median = float(np.median(data))
        std = float(np.std(data)) + 1e-12
        valid = data[np.abs(data - median) < float(sigma) * std]
        if valid.size == 0:
            valid = data
        return {
            'mean': float(valid.mean()),
            'median': float(np.median(valid)),
            'std': float(valid.std()),
            'min': float(valid.min()),
            'max': float(valid.max()),
        }

    @staticmethod
    def histogram(image: np.ndarray,
                 bins: int = 256,
                 channel: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Histogramm für die GUI-Anzeige. Bei RGB: entweder der gewählte
        Kanal oder (channel=None) die mittlere Helligkeit.

        Args:
            image: Eingangsbild (2D oder RGB)
            bins: Anzahl der Bins
            channel: Optionaler Kanal-Index bei RGB

        Returns:
            Tuple (counts, bin_edges)
        """
        img = np.asarray(image, dtype=np.float32)

        if img.ndim == 3:
            if channel is not None and 0 <= int(channel) < img.shape[2]:
                data = img[:, :, int(channel)]
            else:
                data = np.mean(img, axis=2, dtype=np.float32)
        else:
            data = img

        data = data[np.isfinite(data)]
        if data.size:
            lo = min(0.0, float(data.min()))
            hi = max(1.0, float(data.max()))
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            hi = lo + 1.0

        counts, bin_edges = np.histogram(data, bins=max(1, int(bins)),
                                        range=(lo, hi))
        return counts, bin_edges

    # ==================== FARBE / KANAELE ====================

    # Rec.709 Luminanz-Gewichte
    REC709 = (0.2126, 0.7152, 0.0722)

    @staticmethod
    def luminance(image: np.ndarray) -> np.ndarray:
        """
        Luminanz (2D, float32): bei RGB nach Rec.709 gewichtet,
        bei 2D unveraendert, bei anderen Kanalzahlen gemittelt.
        """
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 3:
            if img.shape[2] >= 3:
                w = AstroTools.REC709
                return (img[:, :, 0] * w[0] + img[:, :, 1] * w[1]
                        + img[:, :, 2] * w[2]).astype(np.float32)
            return np.mean(img, axis=2, dtype=np.float32)
        return img

    @staticmethod
    def ensure_rgb(image: np.ndarray) -> np.ndarray:
        """
        Wandelt eine Eingabe in ein RGB-Bild (H, W, 3) float32 um:
        2D -> Kanal repliziert, (H,W,1) -> repliziert, (H,W,2) -> Mittel
        repliziert, (H,W,>=3) -> erste drei Kanaele.
        """
        img = np.asarray(image, dtype=np.float32)
        if img.ndim == 2:
            return np.stack([img, img, img], axis=2)
        c = img.shape[2]
        if c == 1:
            return np.stack([img[:, :, 0]] * 3, axis=2)
        if c == 2:
            g = np.mean(img, axis=2, dtype=np.float32)
            return np.stack([g, g, g], axis=2)
        return np.ascontiguousarray(img[:, :, :3])

    @staticmethod
    def _norm01(data: np.ndarray) -> np.ndarray:
        """
        Robuste 0..1-Normierung: Bilder mit Wertebereich <= 1.5 werden
        nur geclippt, groessere Bereiche (z. B. ADU) ueber das
        99.9-Perzentil skaliert.
        """
        d = np.asarray(data, dtype=np.float32)
        mx = float(d.max()) if d.size else 0.0
        if mx <= 1.5:
            return np.clip(d, 0.0, 1.0)
        hi = float(np.percentile(d, 99.9))
        if hi <= 1e-12:
            return np.zeros_like(d)
        return np.clip(d / hi, 0.0, 1.0)

    @staticmethod
    def channel_mixer(image: np.ndarray,
                      weights: Sequence[Sequence[float]],
                      mix: float = 1.0) -> np.ndarray:
        """
        Kanal-Mixer: out[..., o] = sum_i weights[o][i] * in[..., i].
        `weights` ist eine 3x3-Matrix (Ausgangskanal x Eingangskanal).
        2D-Eingaben werden vorher zu RGB repliziert. `mix` blend zwischen
        Original (0) und gemischtem Ergebnis (1). Rueckgabe immer RGB.

        Args:
            image: Eingangsbild (2D oder RGB)
            weights: 3x3-Matrix [[r_r, r_g, r_b], [g_r, g_g, g_b], [b_r, b_g, b_b]]
            mix: Mischstaerke 0..1

        Returns:
            Gemischtes RGB-Bild (float32)
        """
        img = AstroTools.ensure_rgb(image)
        W = np.asarray(weights, dtype=np.float32).reshape(3, 3)
        out = np.einsum('hwi,oi->hwo', img, W).astype(np.float32)
        m = float(np.clip(mix, 0.0, 1.0))
        if m < 1.0:
            out = img * (1.0 - m) + out * m
        return out.astype(np.float32)

    @staticmethod
    def gradient_map(image: np.ndarray,
                     stops: Sequence[Tuple[float, Sequence[float]]]) -> np.ndarray:
        """
        Gradient Map (Duotone/Tritone): die Luminanz wird ueber
        Stuezstellen auf Farben abgebildet. `stops` ist eine Sequenz von
        (position 0..1, (r, g, b)); die Positionen werden sortiert.
        Rueckgabe ist immer ein RGB-Bild (H, W, 3).

        Args:
            image: Eingangsbild (2D oder RGB)
            stops: Liste von (position, (r, g, b))

        Returns:
            Eingefärbtes RGB-Bild (float32, 0..1)
        """
        lum = AstroTools._norm01(AstroTools.luminance(image))
        positions = np.array([float(p) for p, _ in stops], dtype=np.float64)
        colors = np.array([tuple(c) for _, c in stops], dtype=np.float64)
        order = np.argsort(positions, kind='stable')
        positions = positions[order]
        colors = colors[order]
        out = np.empty(lum.shape + (3,), dtype=np.float32)
        for c in range(3):
            out[:, :, c] = np.interp(lum, positions, colors[:, c]).astype(np.float32)
        return out

    @staticmethod
    def tint_image(image: np.ndarray,
                   color: Sequence[float],
                   strength: float = 1.0,
                   mode: str = 'tint') -> np.ndarray:
        """
        Faerbt ein Bild mit einer Farbe ein. Rueckgabe ist immer RGB.

        Modi:
            'tint':     Luminanz * Farbe (Farbe ersetzen, Helligkeit bleibt)
            'multiply': Original * Farbe (Farbstich / Weissabgleich)
            'duotone':  Gradient Map Schwarz -> Farbe -> Weiss

        Args:
            image: Eingangsbild (2D oder RGB)
            color: (r, g, b) in 0..1 (oder ein einzelner Wert fuer grau)
            strength: 0 = Original, 1 = voll eingefärbt
            mode: 'tint', 'multiply' oder 'duotone'

        Returns:
            Eingefärbtes RGB-Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)
        col = np.asarray(color, dtype=np.float32).ravel()
        if col.size == 1:
            col = np.repeat(col, 3)
        col = col[:3]
        s = float(np.clip(strength, 0.0, 1.0))
        base = AstroTools.ensure_rgb(img)

        if mode == 'multiply':
            tinted = base * col[None, None, :]
        elif mode == 'duotone':
            tinted = AstroTools.gradient_map(img, [
                (0.0, (0.0, 0.0, 0.0)),
                (0.6, tuple(float(v) for v in col)),
                (1.0, (1.0, 1.0, 1.0)),
            ])
        else:  # 'tint'
            lum = AstroTools._norm01(AstroTools.luminance(img))
            tinted = lum[:, :, None] * col[None, None, :]

        out = base * (1.0 - s) + tinted.astype(np.float32) * s
        return out.astype(np.float32)

    @staticmethod
    def apply_astro_filter(image: np.ndarray,
                           filter_key: str,
                           strength: float = 1.0) -> np.ndarray:
        """
        Wendet einen Astro-Filter aus ASTRO_FILTERS an:

        - RGB-Bilder mit 'gains': Kanaele werden mit den Transmissions-
         faktoren multipliziert (Schmalband-Simulation).
        - Graubilder mit 'gains': Einfaerbung mit der charakteristischen
          Filterfarbe ('mono_color').
        - Eintraege mit 'gradient': Gradient Map ueber die Luminanz
          (z. B. Hubble-Palette).

        `strength` blend zwischen Original (0) und Filter (1).
        Rueckgabe ist immer ein RGB-Bild (float32).

        Args:
            image: Eingangsbild (2D oder RGB)
            filter_key: Schluessel aus ASTRO_FILTERS
            strength: 0..1

        Returns:
            Gefiltertes RGB-Bild (float32)
        """
        img = np.asarray(image, dtype=np.float32)
        filt = ASTRO_FILTERS.get(str(filter_key))
        if filt is None:
            raise ValueError(f"Unbekannter Astro-Filter: {filter_key}")
        s = float(np.clip(strength, 0.0, 1.0))
        base = AstroTools.ensure_rgb(img)

        if 'gradient' in filt:
            mapped = AstroTools.gradient_map(img, filt['gradient'])
            out = base * (1.0 - s) + mapped * s
        elif img.ndim == 3 and img.shape[2] >= 3:
            gains = np.asarray(filt['gains'], dtype=np.float32)
            filtered = base * gains[None, None, :]
            out = base * (1.0 - s) + filtered * s
        else:
            col = np.asarray(filt['mono_color'], dtype=np.float32)
            lum = AstroTools._norm01(AstroTools.luminance(img))
            tinted = lum[:, :, None] * col[None, None, :]
            out = base * (1.0 - s) + tinted.astype(np.float32) * s
        return out.astype(np.float32)

    # ==================== HDR / AUTOMATIK ====================

    @staticmethod
    def hdr_multiscale(image: np.ndarray,
                       strength: float = 0.5,
                       scale: float = 32.0) -> np.ndarray:
        """
        HDR-Dynamikkompression (Prinzip wie HDRMultiscaleTransform):
        Die Basis-Ebene (Gauss-Unschärfe mit Sigma `scale`) repraesentiert
        alle Strukturen groesser als ~`scale`. Nur deren hellster Teil
        (oberhalb des 90%-Perzentils) wird mit einer weichen Knie-Kurve
        gestaucht — Himmel, schwache Strukturen, Sterne und alle feinen
        Details (Bild minus Basis) bleiben exakt unveraendert. Ein
        nachfolgender Stretch hebt dann die schwachen Strukturen an, ohne
        dass die hellen Kerne ausbrennen.

        Args:
            image: Eingangsbild (2D oder RGB)
            strength: 0 = kein Effekt, 1 = starke Stauchung der hellsten
                      Grossstrukturen
            scale: Gauss-Sigma der Basis-Ebene in Pixeln; Strukturen
                   groesser als dieser Wert werden komprimiert

        Returns:
            Dynamikkomprimiertes Bild (float32, gleiche Form und Skala)
        """
        img = np.asarray(image, dtype=np.float32)
        k = float(np.clip(strength, 0.0, 1.0)) * 8.0
        if k <= 0.0:
            return img.copy()

        sigma = float(np.clip(scale, 2.0, 512.0))
        base = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

        ax = np.abs(base)
        t = float(np.percentile(ax, 90.0))     # Schwellwert: hellste ~10 %
        norm = float(np.percentile(ax, 99.9))  # oberes Ende
        if norm - t < 1e-12:
            return img.copy()

        over = np.maximum(ax - t, 0.0)
        compressed = np.where(ax <= t, ax,
                              t + over / (1.0 + k * over / (norm - t)))
        compressed = np.sign(base) * compressed

        # Details (img - base) bleiben exakt erhalten
        out = compressed + (img - base)
        return out.astype(np.float32)

    @staticmethod
    def analyze_image(image: np.ndarray) -> Dict[str, Any]:
        """
        Analysiert ein Bild fuer den Automatikmodus der Bildbearbeitung.

        Returns:
            Dict mit 'width', 'height', 'is_rgb', 'background' (robuster
            Median), 'noise' (hochfrequente MAD-Schaetzung, unempfindlich
            gegen Gradienten), 'p50', 'p90', 'p99', 'p999', 'gradient_span',
            'gradient' (bool), 'n_stars', 'fwhm', 'dynamic_range'
            ((p999 - background) / noise)
        """
        img = np.asarray(image, dtype=np.float32)
        gray = AstroTools._to_gray(img)
        gray = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0)
        h, w = gray.shape

        stats = AstroTools.sigma_clip_stats(gray, sigma=3.0)
        bg = float(stats['median'])

        # Rauschen: hochfrequente MAD-Schaetzung (robust gegen Gradienten
        # und Grossstrukturen wie Nebelkerne)
        residual = gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0, sigmaY=2.0)
        med_r = float(np.median(residual))
        noise = float(1.4826 * np.median(np.abs(residual - med_r)))

        p50, p90, p99, p999 = (float(v) for v in
                               np.percentile(gray, [50, 90, 99, 99.9]))
        # Himmelsniveau: unteres Perzentil (robust gegen grossflaechige
        # Nebel, die den Median nach oben ziehen)
        sky = float(np.percentile(gray, 35))

        # Gradienten-Erkennung ueber 3x3-Zellmediane
        cells = []
        for iy in range(3):
            for ix in range(3):
                cell = gray[iy * h // 3:(iy + 1) * h // 3,
                            ix * w // 3:(ix + 1) * w // 3]
                if cell.size:
                    cells.append(float(np.median(cell)))
        span = (max(cells) - min(cells)) if cells else 0.0
        gradient = bool(span > max(3.0 * noise, 0.02 * max(p999, 1e-6)))

        stars = AstroTools.detect_stars(gray, max_stars=100)
        n_stars = int(len(stars['x']))
        fwhm = (AstroTools.measure_fwhm(gray, stars) if n_stars > 0 else 0.0)

        dyn = (p999 - bg) / max(noise, 1e-9)

        return {
            'width': int(w), 'height': int(h),
            'is_rgb': bool(img.ndim == 3 and img.shape[2] == 3),
            'background': bg, 'noise': noise, 'sky': sky,
            'p50': p50, 'p90': p90, 'p99': p99, 'p999': p999,
            'gradient_span': float(span), 'gradient': gradient,
            'n_stars': n_stars, 'fwhm': float(fwhm),
            'dynamic_range': float(dyn),
        }

    # ==================== RESIZE / SELEKTIVE MASKEN ====================

    @staticmethod
    def resize_image(image: np.ndarray,
                     percent: float = 100.0,
                     method: str = 'lanczos') -> np.ndarray:
        """
        Vergroessert/verkleinert ein Bild um `percent` Prozent (Resampling).

        Beim Verkleinern wird flaechenbasiert interpoliert (INTER_AREA,
        vermeidet Aliasing/Moire); 'nearest' bleibt punktgenau. Beim
        Vergroessern: 'lanczos' (Standard), 'bicubic', 'bilinear' oder
        'nearest'.

        Args:
            image: Eingangsbild (2D oder RGB)
            percent: Skalierung in Prozent (100 = unveraendert)
            method: 'lanczos', 'bicubic', 'bilinear' oder 'nearest'

        Returns:
            Skaliertes Bild (float32, gleiche Kanalzahl)
        """
        img = np.asarray(image, dtype=np.float32)
        had_channel_axis = img.ndim == 3 and img.shape[2] == 1
        if had_channel_axis:
            img = img[:, :, 0]
        img = np.ascontiguousarray(img)
        p = float(np.clip(percent, 1.0, 1600.0))
        h, w = img.shape[:2]
        nw = max(1, int(round(w * p / 100.0)))
        nh = max(1, int(round(h * p / 100.0)))
        if (nw, nh) == (w, h):
            return img.copy()
        m = str(method).lower()
        if m == 'nearest':
            interp = cv2.INTER_NEAREST
        elif p < 100.0:
            interp = cv2.INTER_AREA
        elif m == 'bilinear':
            interp = cv2.INTER_LINEAR
        elif m == 'bicubic':
            interp = cv2.INTER_CUBIC
        else:
            interp = cv2.INTER_LANCZOS4
        out = cv2.resize(img, (nw, nh), interpolation=interp)
        if had_channel_axis and out.ndim == 2:
            out = out[:, :, None]
        return np.ascontiguousarray(out, dtype=np.float32)

    @staticmethod
    def brightness_mask(image: np.ndarray,
                        lo: float = 0.6,
                        hi: float = 0.9) -> np.ndarray:
        """
        Weiche Helligkeitsmaske auf der Luminanz (robust auf 0..1
        normiert): 0 unterhalb `lo`, 1 oberhalb `hi`, Smoothstep-
        Uebergang dazwischen.

        Args:
            image: Eingangsbild (2D oder RGB)
            lo: Untergrenze (0..1)
            hi: Obergrenze (0..1)

        Returns:
            2D-Maske (H, W) float32, Werte 0..1
        """
        lum = AstroTools._norm01(AstroTools.luminance(image))
        lo = float(lo)
        hi = float(hi)
        if hi < lo:
            lo, hi = hi, lo  # vertauschte Grenzen tauschen (weicher Ramp
                             # in Gegenrichtung) statt stiller harter Kante
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        t = np.clip((lum - lo) / (hi - lo), 0.0, 1.0)
        m = t * t * (3.0 - 2.0 * t)
        return m.astype(np.float32)

    @staticmethod
    def apply_mask(base: np.ndarray,
                   adjusted: np.ndarray,
                   mask: np.ndarray,
                   invert: bool = False,
                   strength: float = 1.0) -> np.ndarray:
        """
        Blend `adjusted` ueber `base` mithilfe einer weichen Maske
        (1 = `adjusted` voll sichtbar, 0 = `base` bleibt). Die Maske
        wird bei Bedarf auf die Bildgroesse skaliert; Mono/RGB-
        Kombinationen werden angeglichen.

        Args:
            base: Originalbild (2D oder RGB)
            adjusted: veraendertes Bild (z. B. Ergebnis eines Farbwerkzeugs)
            mask: 2D-Maske (0..1), beliebige Groesse
            invert: Maske umkehren (Effekt nur ausserhalb der Auswahl)
            strength: zusaetzliche Abschwaechung der Maske (0..1)

        Returns:
            Geblendetes Bild (float32)
        """
        b = np.asarray(base, dtype=np.float32)
        a = np.asarray(adjusted, dtype=np.float32)
        m = np.asarray(mask, dtype=np.float32)
        if m.ndim == 3:
            m = m.mean(axis=2, dtype=np.float32)
        if m.shape != b.shape[:2]:
            m = cv2.resize(m, (b.shape[1], b.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        if invert:
            m = 1.0 - m
        s = float(np.clip(strength, 0.0, 1.0))
        if s < 1.0:
            m = m * s
        if a.ndim == 3 and b.ndim == 2:
            b = AstroTools.ensure_rgb(b)
        elif b.ndim == 3 and a.ndim == 2:
            a = AstroTools.ensure_rgb(a)
        if b.ndim == 3 and m.ndim == 2:
            m = m[:, :, None]
        out = b * (1.0 - m) + a * m
        return out.astype(np.float32)


# ==================== ASTRO-FILTER-DEFINITIONEN ====================
# gains:      Kanal-Transmission fuer RGB-Bilder (R, G, B)
# mono_color: charakteristische Farbe zum Einfaerben von Graubildern
# gradient:   Stuezstellen (position, (r, g, b)) fuer Gradient-Map-Paletten
ASTRO_FILTERS: Dict[str, Dict[str, Any]] = {
    "luminance": {
        "label": "Luminanz (aus)",
        "gains": (1.0, 1.0, 1.0),
        "mono_color": (1.0, 1.0, 1.0),
    },
    "ha": {
        "label": "Ha (rot)",
        "gains": (1.0, 0.06, 0.04),
        "mono_color": (1.0, 0.18, 0.12),
    },
    "oiii": {
        "label": "OIII (türkis)",
        "gains": (0.04, 0.70, 0.90),
        "mono_color": (0.25, 0.90, 0.85),
    },
    "sii": {
        "label": "SII (tiefrot)",
        "gains": (0.95, 0.03, 0.02),
        "mono_color": (0.95, 0.12, 0.06),
    },
    "nii": {
        "label": "NII (orange)",
        "gains": (1.0, 0.15, 0.05),
        "mono_color": (1.0, 0.35, 0.12),
    },
    "hbeta": {
        "label": "Hβ (blau)",
        "gains": (0.05, 0.30, 0.95),
        "mono_color": (0.35, 0.55, 1.0),
    },
    "hubble": {
        "label": "Hubble-Palette (SHO)",
        "gradient": [
            (0.00, (0.00, 0.00, 0.00)),
            (0.25, (0.03, 0.08, 0.35)),
            (0.50, (0.10, 0.45, 0.50)),
            (0.75, (0.85, 0.65, 0.15)),
            (1.00, (1.00, 0.95, 0.85)),
        ],
    },
    "hoo": {
        "label": "HOO-Look (Ha+OIII)",
        "gradient": [
            (0.00, (0.00, 0.00, 0.00)),
            (0.30, (0.05, 0.12, 0.40)),
            (0.55, (0.15, 0.50, 0.55)),
            (0.80, (0.90, 0.40, 0.10)),
            (1.00, (1.00, 0.90, 0.75)),
        ],
    },
    "gold": {
        "label": "Gold / Sepia",
        "gradient": [
            (0.00, (0.00, 0.00, 0.00)),
            (0.50, (0.45, 0.28, 0.08)),
            (1.00, (1.00, 0.90, 0.65)),
        ],
    },
    "moonlight": {
        "label": "Mondlicht (blau)",
        "gradient": [
            (0.00, (0.00, 0.00, 0.00)),
            (0.50, (0.10, 0.20, 0.45)),
            (1.00, (0.75, 0.85, 1.00)),
        ],
    },
}
