"""Reference-based quality metrics; never infer clean targets from noisy audio."""

import numpy as np
from numpy.typing import ArrayLike


def _pair(estimate: ArrayLike, reference: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(estimate, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape or not a.size:
        raise ValueError("Metrics require equal nonempty mono signals")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Metrics require finite samples")
    return a, b


def snr_db(estimate: ArrayLike, clean: ArrayLike) -> float:
    """SNR against an aligned, known clean target (dB)."""
    output, target = _pair(estimate, clean)
    signal_energy = float(np.dot(target, target))
    error = output - target
    error_energy = float(np.dot(error, error))
    if signal_energy == 0:
        raise ValueError("Clean target is silent")
    if error_energy == 0:
        return float("inf")
    return 10 * np.log10(signal_energy / error_energy)


def si_sdr_db(estimate: ArrayLike, clean: ArrayLike) -> float:
    """Scale-invariant signal-to-distortion ratio for aligned signals (dB)."""
    output, target = _pair(estimate, clean)
    output = output - output.mean()
    target = target - target.mean()
    target_energy = float(np.dot(target, target))
    if target_energy == 0:
        raise ValueError("Clean target is silent")
    scale = float(np.dot(output, target)) / target_energy
    projection = scale * target
    projection_energy = float(np.dot(projection, projection))
    error = output - projection
    error_energy = float(np.dot(error, error))
    if projection_energy == 0:
        return float("-inf")
    if error_energy == 0:
        return float("inf")
    return 10 * np.log10(projection_energy / error_energy)
