"""Conservative, non-neural voice protection heuristic."""

from math import isfinite

import numpy as np
from numpy.typing import NDArray


class VoiceActivityDetector:
    """Estimate a bounded speech-preservation confidence from audio features.

    The result is not a calibrated probability and cannot identify a speaker.
    Near-primary energy and voiced periodicity trigger protection; tonal noise
    may also trigger it, which is safer than erasing potentially useful voice.
    """

    def __init__(
        self, sample_rate: int, history_samples: int = 1024, relative_threshold_db: float = 2.0
    ) -> None:
        if (
            sample_rate <= 0
            or history_samples < 256
            or not isfinite(relative_threshold_db)
            or not -60 <= relative_threshold_db <= 60
        ):
            raise ValueError("Invalid VAD settings")
        self.sample_rate = sample_rate
        self.relative_threshold_db = relative_threshold_db
        self.history = np.zeros(history_samples, dtype=np.float64)
        self.confidence = 0.0

    def reset(self) -> None:
        self.history.fill(0)
        self.confidence = 0.0

    def process(self, primary: NDArray[np.float64], reference: NDArray[np.float64]) -> float:
        if primary.ndim != 1 or reference.shape != primary.shape or not primary.size:
            raise ValueError("Expected equal mono blocks")
        if not np.all(np.isfinite(primary)) or not np.all(np.isfinite(reference)):
            raise ValueError("Voice detector inputs must contain only finite samples")
        count = min(primary.size, self.history.size)
        self.history[:-count] = self.history[count:]
        self.history[-count:] = primary[-count:]
        primary_rms = float(np.sqrt(np.mean(primary**2)))
        reference_rms = float(np.sqrt(np.mean(reference**2)))
        if primary_rms < 1e-5:
            self.confidence *= 0.8
            return self.confidence
        ratio_db = 20 * np.log10((primary_rms + 1e-12) / (reference_rms + 1e-12))
        near_primary = float(np.clip((ratio_db - self.relative_threshold_db + 6) / 10, 0, 1))

        signal = self.history - self.history.mean()
        spectrum = np.fft.rfft(signal, n=2 * len(signal))
        correlation = np.fft.irfft(spectrum * np.conj(spectrum))[: len(signal)]
        low_lag = max(1, int(self.sample_rate / 500))
        high_lag = min(len(signal) - 1, int(self.sample_rate / 80))
        periodicity = (
            float(np.max(correlation[low_lag : high_lag + 1]) / (correlation[0] + 1e-12))
            if high_lag >= low_lag
            else 0.0
        )
        power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
        low_bin = max(1, int(100 * len(signal) / self.sample_rate))
        high_bin = min(len(power), int(3000 * len(signal) / self.sample_rate) + 1)
        band = power[low_bin:high_bin]
        flatness = (
            float(np.exp(np.mean(np.log(band + 1e-12))) / (np.mean(band) + 1e-12))
            if band.size
            else 1.0
        )
        harmonic = float(np.clip((periodicity - 0.2) / 0.5, 0, 1)) * float(
            np.clip((0.85 - flatness) / 0.55, 0, 1)
        )
        raw = max(near_primary, harmonic)
        self.confidence = max(raw, self.confidence * 0.92)
        return self.confidence
