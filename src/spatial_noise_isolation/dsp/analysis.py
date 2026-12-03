"""Signal analysis utilities with explicit units and edge-case handling."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import correlate, correlation_lags


def rms(signal: ArrayLike) -> float:
    values = np.asarray(signal, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0


def dbfs(signal: ArrayLike) -> float:
    level = rms(signal)
    return float(20 * np.log10(level)) if level > 0 else float("-inf")


def peak_dbfs(signal: ArrayLike) -> float:
    values = np.asarray(signal, dtype=np.float64)
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    return float(20 * np.log10(peak)) if peak > 0 else float("-inf")


def gcc_phat(
    primary: ArrayLike, reference: ArrayLike, sample_rate: int, max_delay_ms: float = 30.0
) -> tuple[float, float, NDArray[np.float64]]:
    """Return reference lag in samples, peak confidence, and correlation curve.

    A positive lag means the reference arrives after the primary. Silence yields
    zero lag and zero confidence. Confidence is a peak-to-RMS heuristic.
    """
    x = np.asarray(primary, dtype=np.float64).ravel()
    y = np.asarray(reference, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2 or sample_rate <= 0:
        raise ValueError("Expected equal nonempty signals and positive sample rate")
    x = x - x.mean()
    y = y - y.mean()
    if not np.any(x) or not np.any(y):
        return 0.0, 0.0, np.zeros(1)
    n = 1 << (2 * x.size - 1).bit_length()
    cross = np.fft.rfft(y, n=n) * np.conj(np.fft.rfft(x, n=n))
    cross /= np.maximum(np.abs(cross), np.finfo(float).eps)
    corr = np.fft.irfft(cross, n=n)
    radius = min(int(sample_rate * max_delay_ms / 1000), x.size - 1)
    window = np.concatenate((corr[-radius:], corr[: radius + 1])) if radius else corr[:1]
    peak = int(np.argmax(np.abs(window)))
    lag = float(peak - radius)
    if 0 < peak < window.size - 1:
        left, center, right = np.abs(window[peak - 1 : peak + 2])
        curvature = left - 2 * center + right
        if curvature < -1e-12:
            lag += float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    confidence = float(abs(window[peak]) / (np.sqrt(np.mean(window**2)) + 1e-12))
    return lag, confidence, window


def normalized_correlation(x: ArrayLike, y: ArrayLike) -> tuple[NDArray, NDArray]:
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("Signals must not be empty")
    a = a - a.mean()
    b = b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    values = correlate(a, b, mode="full", method="fft")
    if scale:
        values /= scale
    return correlation_lags(a.size, b.size, mode="full"), values
