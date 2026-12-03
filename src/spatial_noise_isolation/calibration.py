"""Voice-only relative transfer-function estimate and local profile storage."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import stft

from .dsp.analysis import dbfs, peak_dbfs
from .synchronization import estimate_delay


@dataclass(frozen=True, slots=True)
class AcousticProfile:
    sample_rate: int
    fft_size: int
    hop_size: int
    reference_lag_samples: float
    delay_confidence: float
    transfer_real: tuple[float, ...]
    transfer_imag: tuple[float, ...]
    coherence: tuple[float, ...]
    created_at_utc: str | None = None
    primary_rms_dbfs: float | None = None
    reference_rms_dbfs: float | None = None
    primary_peak_dbfs: float | None = None
    reference_peak_dbfs: float | None = None
    voice_band_coherence: float | None = None
    quality_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        bins = self.fft_size // 2 + 1
        if self.sample_rate <= 0 or self.fft_size < 2 or not 0 < self.hop_size <= self.fft_size:
            raise ValueError("Invalid calibration dimensions")
        if any(
            len(values) != bins
            for values in (self.transfer_real, self.transfer_imag, self.coherence)
        ):
            raise ValueError("Calibration spectra do not match fft_size")
        values = np.concatenate((self.transfer_real, self.transfer_imag, self.coherence))
        if not np.all(np.isfinite(values)) or any(not 0 <= item <= 1 for item in self.coherence):
            raise ValueError("Calibration profile contains invalid spectral values")
        if not np.isfinite(self.reference_lag_samples) or not np.isfinite(self.delay_confidence):
            raise ValueError("Calibration delay is not finite")
        for name in (
            "primary_rms_dbfs",
            "reference_rms_dbfs",
            "primary_peak_dbfs",
            "reference_peak_dbfs",
            "voice_band_coherence",
        ):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.voice_band_coherence is not None and not 0 <= self.voice_band_coherence <= 1:
            raise ValueError("voice_band_coherence must be in [0, 1]")
        if not isinstance(self.quality_flags, tuple) or any(
            not isinstance(flag, str) for flag in self.quality_flags
        ):
            raise ValueError("quality_flags must be a tuple of strings")

    def transfer(self) -> NDArray[np.complex128]:
        return np.asarray(self.transfer_real) + 1j * np.asarray(self.transfer_imag)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AcousticProfile":
        data = json.loads(path.read_text(encoding="utf-8"))
        for name in ("transfer_real", "transfer_imag", "coherence", "quality_flags"):
            if name not in data and name == "quality_flags":
                continue
            data[name] = tuple(data[name])
        return cls(**data)


def calibrate_voice(
    primary: ArrayLike,
    reference: ArrayLike,
    sample_rate: int,
    fft_size: int = 1024,
    hop_size: int = 256,
) -> AcousticProfile:
    """Estimate H21 on a recording containing clean speech from the local user.

    Caller must ensure sufficiently clean voice-only material; mixed noise
    violates the estimate. Coherence is estimated across multiple frames.
    """
    x = np.asarray(primary, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or x.size < fft_size * 2:
        raise ValueError("Expected matching voice-only recordings of at least two FFT windows")
    if not 0 < hop_size <= fft_size or sample_rate <= 0:
        raise ValueError("Invalid sample rate or STFT dimensions")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Calibration audio must be finite")
    if np.mean(x * x) < 1e-8:
        raise ValueError("Primary voice level is too low")
    if np.mean(y * y) < 1e-8:
        raise ValueError("Reference voice level is too low")
    if np.var(x) < 1e-8 or np.var(y) < 1e-8:
        raise ValueError("Calibration recording has no usable voice-band energy")
    lag = estimate_delay(x, y, sample_rate)
    _, _, x_stft = stft(x, sample_rate, nperseg=fft_size, noverlap=fft_size - hop_size)
    _, _, y_stft = stft(y, sample_rate, nperseg=fft_size, noverlap=fft_size - hop_size)
    p21 = np.mean(y_stft * np.conj(x_stft), axis=1)
    p11 = np.mean(np.abs(x_stft) ** 2, axis=1)
    p22 = np.mean(np.abs(y_stft) ** 2, axis=1)
    floor = max(float(np.max(p11)), 1e-12) * 1e-5
    transfer = p21 / (p11 + floor)
    coherence = np.abs(p21) ** 2 / (p11 * p22 + floor**2)
    coherence = np.clip(coherence, 0, 1)
    frequencies = np.fft.rfftfreq(fft_size, 1 / sample_rate)
    voice_bins = (frequencies >= 100) & (frequencies <= min(8_000, sample_rate / 2))
    if not np.any(voice_bins):
        voice_bins = np.ones_like(frequencies, dtype=bool)
    if np.sum(p11[voice_bins]) <= 1e-12:
        raise ValueError("Primary recording has no usable voice-band energy")
    energetic = voice_bins & (p11 >= np.max(p11[voice_bins]) * 1e-3)
    quality_coherence = float(
        np.sum(coherence[energetic] * p11[energetic]) / np.sum(p11[energetic])
    )
    primary_level = dbfs(x)
    reference_level = dbfs(y)
    flags = []
    if quality_coherence < 0.4:
        flags.append("low_voice_band_coherence")
    if lag.confidence < 5:
        flags.append("uncertain_delay")
    if primary_level - reference_level > 30:
        flags.append("weak_reference")
    if np.mean(np.abs(x) >= 0.999) > 0.001 or np.mean(np.abs(y) >= 0.999) > 0.001:
        flags.append("possible_clipping")
    return AcousticProfile(
        sample_rate,
        fft_size,
        hop_size,
        lag.reference_lag_samples,
        lag.confidence,
        tuple(float(v) for v in transfer.real),
        tuple(float(v) for v in transfer.imag),
        tuple(float(v) for v in coherence),
        created_at_utc=datetime.now(UTC).isoformat(),
        primary_rms_dbfs=primary_level,
        reference_rms_dbfs=reference_level,
        primary_peak_dbfs=peak_dbfs(x),
        reference_peak_dbfs=peak_dbfs(y),
        voice_band_coherence=quality_coherence,
        quality_flags=tuple(flags),
    )
