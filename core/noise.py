"""
Noise Module
Rausch-Schätzung und SNR-Berechnung für Astrofotografie

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import numpy as np
import cv2
from typing import Dict


def estimate_noise(image: np.ndarray) -> float:
    """
    Schätzt das Rauschen eines Bildes robust über die MAD
    der Differenz zum Median-Filter.

    Args:
        image: Eingangsbild (2D oder RGB)

    Returns:
        Geschätzte Rausch-Standardabweichung
    """
    if len(image.shape) == 3:
        image = np.mean(image, axis=2)

    img = image.astype(np.float32)
    median = cv2.medianBlur(img, 3)
    residual = img - median

    mad = np.median(np.abs(residual - np.median(residual)))
    noise = 1.4826 * mad

    if noise < 1e-10:
        noise = float(np.std(residual))

    return float(noise)


def estimate_background(image: np.ndarray) -> float:
    """
    Schätzt den Hintergrundpegel (Median).
    """
    if len(image.shape) == 3:
        image = np.mean(image, axis=2)
    return float(np.median(image))


def estimate_snr(image: np.ndarray,
                 signal_percentile: float = 99.5) -> float:
    """
    Schätzt das Signal-to-Noise-Ratio eines Bildes.

    Signal = helle Pixel (Percentile) minus Hintergrund
    Rauschen = robuste MAD-Schätzung

    Args:
        image: Eingangsbild
        signal_percentile: Percentile für die Signal-Schätzung

    Returns:
        SNR (linear, nicht in dB)
    """
    if len(image.shape) == 3:
        image = np.mean(image, axis=2)

    img = image.astype(np.float32)
    background = float(np.median(img))
    signal = float(np.percentile(img, signal_percentile)) - background
    noise = estimate_noise(img)

    if noise < 1e-10:
        return 0.0

    return max(0.0, signal) / noise


def compare_noise(single_frame: np.ndarray,
                  stacked: np.ndarray,
                  num_frames: int = 1) -> Dict[str, float]:
    """
    Vergleicht Rauschen und SNR zwischen Einzelbild und Stack.

    Args:
        single_frame: Ein einzelnes (kalibriertes) Frame
        stacked: Das gestackte Ergebnis
        num_frames: Anzahl der gestackten Frames (für Erwartungswert)

    Returns:
        Dictionary mit Kennzahlen
    """
    noise_single = estimate_noise(single_frame)
    noise_stacked = estimate_noise(stacked)
    snr_single = estimate_snr(single_frame)
    snr_stacked = estimate_snr(stacked)

    improvement = noise_single / noise_stacked if noise_stacked > 1e-10 else 0.0
    expected = float(np.sqrt(max(num_frames, 1)))

    return {
        'noise_single': noise_single,
        'noise_stacked': noise_stacked,
        'snr_single': snr_single,
        'snr_stacked': snr_stacked,
        'improvement_factor': improvement,
        'expected_factor': expected,
        'efficiency': improvement / expected if expected > 0 else 0.0,
        'num_frames': num_frames,
    }


def format_noise_report(comparison: Dict[str, float]) -> str:
    """
    Formatiert einen Rauschvergleich als Textbericht.
    """
    lines = [
        "=" * 60,
        "RAUSCH- & SNR-BERICHT",
        "=" * 60,
        f"Frames gestackt:        {int(comparison['num_frames'])}",
        f"Rauschen Einzelbild:    {comparison['noise_single']:.5f}",
        f"Rauschen Stack:         {comparison['noise_stacked']:.5f}",
        f"SNR Einzelbild:         {comparison['snr_single']:.2f}",
        f"SNR Stack:              {comparison['snr_stacked']:.2f}",
        f"Rauschreduktion:        {comparison['improvement_factor']:.2f}x "
        f"(erwartet: ~{comparison['expected_factor']:.2f}x = sqrt(N))",
        f"Effizienz:              {comparison['efficiency'] * 100:.1f}%",
        "=" * 60,
    ]
    return "\n".join(lines)
