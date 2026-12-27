"""
GPU Module
OpenCL-Beschleunigung fuer rechenintensive Stacking-Methoden (AMD/NVIDIA/Intel)

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.

Die Kernel parallelisieren ueber Ausgabepixel: Jedes Work-Item verarbeitet
ein Pixel ueber alle Frames.

Unterstuetzt werden nur 'median' und 'sigma_clip' - die auf der CPU
rechenintensiv sind und auf der GPU um Faktoren von 20-100x schneller
laufen (gemessen auf AMD RX 7600S).

'mean', 'sum' und gewichtetes Stacking bleiben bewusst auf der CPU:
Sie sind speicherbandbreiten-limitiert, und der PCIe-Transfer zur GPU
frisst den Vorteil (Messwerte: GPU 0.5-1.2x = gleich schnell bis langsamer).
Dasselbe gilt fuer die pixelweise Kalibrierung.

Bei kleinen Serien (< MIN_GPU_ELEMS) oder ohne OpenCL greift
automatisch der CPU-Fallback. Winsorized Sigma Clipping, Drizzle, HDR,
Comet und Mosaik bleiben ebenfalls CPU.
"""

import numpy as np
from typing import List, Optional

try:
    import pyopencl as cl
    import pyopencl.array as cl_array
    PYOPENCL_AVAILABLE = True
except ImportError:
    PYOPENCL_AVAILABLE = False


KERNEL_SOURCE = r"""
// Per-Pixel Minimum/Maximum (fuer Median-Suche)
__kernel void pixel_minmax(__global const float* frames,
                           __global float* pmin,
                           __global float* pmax,
                           const int n, const int npix) {
    const int p = get_global_id(0);
    if (p >= npix) return;
    float lo = 3.402823466e+38F;
    float hi = -3.402823466e+38F;
    for (int i = 0; i < n; i++) {
        float v = frames[(size_t)i * (size_t)npix + (size_t)p];
        lo = fmin(lo, v);
        hi = fmax(hi, v);
    }
    pmin[p] = lo;
    pmax[p] = hi;
}

// Median ueber Binaersuche: findet das (target+1)-kleinste Element.
// Jede Iteration zaehlt Werte unter der Mitte -> O(40 * n) ohne Zusatzspeicher.
__kernel void median_search(__global const float* frames,
                            __global const float* pmin,
                            __global const float* pmax,
                            __global float* out,
                            const int n, const int npix, const int target) {
    const int p = get_global_id(0);
    if (p >= npix) return;
    float lo = pmin[p];
    float hi = pmax[p];
    for (int iter = 0; iter < 40; iter++) {
        if (hi - lo <= 1e-7f * (fabs(hi) + fabs(lo)) + 1e-12f) break;
        float mid = 0.5f * (lo + hi);
        int count = 0;
        for (int i = 0; i < n; i++) {
            if (frames[(size_t)i * (size_t)npix + (size_t)p] < mid) count++;
        }
        if (count > target) hi = mid; else lo = mid;
    }
    out[p] = 0.5f * (lo + hi);
}

// Sigma Clipping - spiegelt exakt die CPU-Semantik von
// Stacker.stack_sigma_clip: Werte werden auf [mean +/- sigma*std]
// GECLIPT (winsorisiert), nicht verworfen. Std zweipassig berechnet
// fuer numerische Stabilitaet bei hohen ADU-Werten.
__kernel void sigma_clip(__global const float* frames,
                         __global float* out,
                         const int n, const int npix,
                         const float sigma, const int max_iter) {
    const int p = get_global_id(0);
    if (p >= npix) return;

    // Initiale Statistik (zweipassig)
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        s += frames[(size_t)i * (size_t)npix + (size_t)p];
    }
    float mean = s / (float)n;

    float q = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = frames[(size_t)i * (size_t)npix + (size_t)p] - mean;
        q += d * d;
    }
    float std = sqrt(q / (float)n);

    for (int iter = 0; iter < max_iter; iter++) {
        float lo = mean - sigma * std;
        float hi = mean + sigma * std;

        // Geclipptes Mittel
        float cs = 0.0f;
        for (int i = 0; i < n; i++) {
            float v = frames[(size_t)i * (size_t)npix + (size_t)p];
            cs += fmin(fmax(v, lo), hi);
        }
        float new_mean = cs / (float)n;

        // Geclippte Std (zweipassig)
        float cq = 0.0f;
        for (int i = 0; i < n; i++) {
            float v = frames[(size_t)i * (size_t)npix + (size_t)p];
            float d = fmin(fmax(v, lo), hi) - new_mean;
            cq += d * d;
        }
        float new_std = sqrt(cq / (float)n);

        // Konvergenz wie np.allclose(rtol=1e-5, atol=1e-8)
        if (fabs(new_mean - mean) <= 1e-5f * fabs(mean) + 1e-8f) {
            break;  // wie CPU: alten mean behalten
        }
        mean = new_mean;
        std = new_std;
    }

    out[p] = mean;
}
"""

# Ab dieser Groesse (Pixel * Frames) lohnt sich die GPU ueberhaupt
MIN_GPU_ELEMS = 1_000_000

# Upload-Groesse pro Chunk (in Float-Elementen): 64M * 4 Byte = 256 MB
CHUNK_ELEMS = 64 * 1024 * 1024

# Nur diese Methoden werden auf der GPU beschleunigt
GPU_METHODS = ('median', 'sigma_clip')


class GPUAccelerator:
    """
    OpenCL-Beschleuniger mit automatischer Device-Erkennung und CPU-Fallback.

    stack() gibt None zurueck, wenn die GPU nicht verfuegbar, die Methode
    nicht unterstuetzt oder die Serie zu klein ist - der Aufrufer faellt
    dann auf CPU zurueck.
    """

    def __init__(self):
        self._initialized = False
        self.available = False
        self.device_name = ""
        self._ctx = None
        self._queue = None
        self._prg = None
        self._k_pixel_minmax = None
        self._k_median_search = None
        self._k_sigma_clip = None

    def _ensure_init(self) -> bool:
        """Initialisiert OpenCL lazy. Gibt True bei Erfolg zurueck."""
        if self._initialized:
            return self.available

        self._initialized = True

        if not PYOPENCL_AVAILABLE:
            return False

        try:
            platforms = cl.get_platforms()
            if not platforms:
                return False

            # Beste GPU waehlen: GPU-Typ, dann meiste Compute Units
            best_device = None
            best_score = -1
            for platform in platforms:
                for device in platform.get_devices():
                    is_gpu = bool(device.type & cl.device_type.GPU)
                    score = (1 if is_gpu else 0) * 100000 + device.max_compute_units
                    if score > best_score:
                        best_score = score
                        best_device = device

            if best_device is None:
                return False

            self._ctx = cl.Context(devices=[best_device])
            self._queue = cl.CommandQueue(self._ctx)
            self._prg = cl.Program(self._ctx, KERNEL_SOURCE).build()

            # Kernel-Objekte cachen (vermeidet RepeatedKernelRetrieval-Warnungen)
            self._k_pixel_minmax = cl.Kernel(self._prg, 'pixel_minmax')
            self._k_median_search = cl.Kernel(self._prg, 'median_search')
            self._k_sigma_clip = cl.Kernel(self._prg, 'sigma_clip')

            self.device_name = best_device.name
            self.available = True

        except Exception as e:
            print(f"OpenCL-Initialisierung fehlgeschlagen: {e}")
            self.available = False

        return self.available

    # ==================== STACKING ====================

    def stack(self,
              method: str,
              images: List[np.ndarray],
              sigma: float = 2.0,
              max_iterations: int = 5) -> Optional[np.ndarray]:
        """
        Stackt Bilder auf der GPU (nur 'median' und 'sigma_clip').

        Args:
            method: 'median' oder 'sigma_clip'
            images: Liste von Bildern (gleiche Form)
            sigma: Sigma fuer sigma_clip
            max_iterations: Iterationen fuer sigma_clip

        Returns:
            Gestacktes Bild oder None (Fallback auf CPU)
        """
        if not self._ensure_init():
            return None

        if not images:
            return None

        if method not in GPU_METHODS:
            return None

        try:
            n = len(images)
            original_shape = images[0].shape
            flat_images = [np.ascontiguousarray(img, dtype=np.float32).reshape(-1)
                           for img in images]
            npix = flat_images[0].size

            if any(img.size != npix for img in flat_images):
                return None  # Unterschiedliche Groessen -> CPU

            if n * npix < MIN_GPU_ELEMS:
                return None  # Zu klein, Transfer-Overhead ueberwiegt

            out = np.empty(npix, dtype=np.float32)

            # In Chunks ueber die Pixel arbeiten (begrenzt GPU-Speicher)
            chunk_pix = max(1, CHUNK_ELEMS // n)

            for start in range(0, npix, chunk_pix):
                end = min(start + chunk_pix, npix)
                cpix = end - start

                # Chunk zusammenstellen: (n, cpix)
                chunk = np.stack([img[start:end] for img in flat_images])
                frames_buf = cl_array.to_device(self._queue, chunk)
                out_buf = cl_array.empty(self._queue, (cpix,), dtype=np.float32)

                if method == 'median':
                    pmin_buf = cl_array.empty(self._queue, (cpix,), dtype=np.float32)
                    pmax_buf = cl_array.empty(self._queue, (cpix,), dtype=np.float32)

                    self._k_pixel_minmax(
                        self._queue, (cpix,), None,
                        frames_buf.data, pmin_buf.data, pmax_buf.data,
                        np.int32(n), np.int32(cpix)
                    )

                    if n % 2 == 1:
                        self._k_median_search(
                            self._queue, (cpix,), None,
                            frames_buf.data, pmin_buf.data, pmax_buf.data,
                            out_buf.data,
                            np.int32(n), np.int32(cpix), np.int32(n // 2)
                        )
                        self._queue.finish()
                        out[start:end] = out_buf.get(self._queue)
                    else:
                        # Gerades n: Mittel aus den beiden mittleren Werten
                        tmp_buf = cl_array.empty(self._queue, (cpix,), dtype=np.float32)
                        self._k_median_search(
                            self._queue, (cpix,), None,
                            frames_buf.data, pmin_buf.data, pmax_buf.data,
                            out_buf.data,
                            np.int32(n), np.int32(cpix), np.int32(n // 2 - 1)
                        )
                        self._k_median_search(
                            self._queue, (cpix,), None,
                            frames_buf.data, pmin_buf.data, pmax_buf.data,
                            tmp_buf.data,
                            np.int32(n), np.int32(cpix), np.int32(n // 2)
                        )
                        self._queue.finish()
                        a = out_buf.get(self._queue)
                        b = tmp_buf.get(self._queue)
                        out[start:end] = 0.5 * (a + b)

                elif method == 'sigma_clip':
                    self._k_sigma_clip(
                        self._queue, (cpix,), None,
                        frames_buf.data, out_buf.data,
                        np.int32(n), np.int32(cpix),
                        np.float32(sigma), np.int32(max_iterations)
                    )
                    self._queue.finish()
                    out[start:end] = out_buf.get(self._queue)

            return out.reshape(original_shape)

        except Exception as e:
            print(f"GPU-Stacking fehlgeschlagen ({e}) - Fallback auf CPU")
            return None

    # ==================== INFO ====================

    def get_info(self) -> str:
        """Gibt eine Beschreibung der GPU-Situation zurueck"""
        if not PYOPENCL_AVAILABLE:
            return "PyOpenCL nicht installiert (pip install pyopencl)"
        if not self._ensure_init():
            return "Keine OpenCL-GPU verfuegbar"
        return self.device_name
