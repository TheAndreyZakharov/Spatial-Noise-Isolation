"""Bounded, read-only spectral and spatial analysis of recent live samples."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import coherence, csd, welch

from ..dsp.analysis import gcc_phat, normalized_correlation


@dataclass(frozen=True, slots=True)
class AnalysisSnapshot:
    frequencies_hz: NDArray[np.float64]
    primary_spectrum_dbfs: NDArray[np.float64]
    reference_spectrum_dbfs: NDArray[np.float64]
    output_spectrum_dbfs: NDArray[np.float64]
    correlation_lags: NDArray[np.int64]
    correlation: NDArray[np.float64]
    gcc_lags: NDArray[np.int64]
    gcc_correlation: NDArray[np.float64]
    reference_lag_samples: float
    delay_confidence: float
    coherence_frequencies_hz: NDArray[np.float64]
    coherence: NDArray[np.float64]
    phase_radians: NDArray[np.float64]


def analyze_recent(
    primary: ArrayLike, reference: ArrayLike, output: ArrayLike, sample_rate: int
) -> AnalysisSnapshot:
    signals = [np.asarray(item, dtype=np.float64) for item in (primary, reference, output)]
    if sample_rate <= 0 or any(item.ndim != 1 or item.size < 1024 for item in signals):
        raise ValueError("Analysis requires at least 1024 mono samples at a valid rate")
    if len({item.size for item in signals}) != 1 or any(
        not np.all(np.isfinite(item)) for item in signals
    ):
        raise ValueError("Analysis signals must be equal-sized and finite")
    length = signals[0].size
    window = np.hanning(length + 1)[:-1]
    frequencies = np.fft.rfftfreq(length, 1 / sample_rate)
    spectra = [
        20 * np.log10(np.maximum(2 * np.abs(np.fft.rfft(item * window)) / window.sum(), 1e-8))
        for item in signals
    ]
    lags, correlation = normalized_correlation(signals[0][-2048:], signals[1][-2048:])
    max_lag = min(512, len(lags) // 2)
    select = np.abs(lags) <= max_lag
    primary = signals[0]
    reference = signals[1]
    delay, confidence, gcc_curve = gcc_phat(primary[-2048:], reference[-2048:], sample_rate)
    gcc_lags = np.arange(gcc_curve.size, dtype=np.int64) - gcc_curve.size // 2
    with np.errstate(divide="ignore", invalid="ignore"):
        frequencies_coh, values = coherence(primary, reference, fs=sample_rate, nperseg=1024)
    _, cross = csd(primary, reference, fs=sample_rate, nperseg=1024)
    _, primary_psd = welch(primary, fs=sample_rate, nperseg=1024)
    _, reference_psd = welch(reference, fs=sample_rate, nperseg=1024)
    reliable = (primary_psd > primary_psd.max() * 1e-5) & (
        reference_psd > reference_psd.max() * 1e-5
    )
    phase = np.where(reliable, np.angle(cross), np.nan)
    return AnalysisSnapshot(
        frequencies,
        spectra[0],
        spectra[1],
        spectra[2],
        lags[select].astype(np.int64),
        correlation[select],
        gcc_lags,
        gcc_curve,
        delay,
        confidence,
        frequencies_coh,
        np.nan_to_num(values),
        phase,
    )
