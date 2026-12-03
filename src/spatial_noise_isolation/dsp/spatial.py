"""Causal two-microphone reference blocking and combined suppression."""

import numpy as np
from numpy.typing import NDArray

from ..calibration import AcousticProfile
from ..config import SNIConfig
from .adaptive import AdaptiveFilter
from .spectral import SpectralSuppressor
from .stft import StreamingSTFT


class DelayLine:
    def __init__(self, length: int, hop_size: int) -> None:
        if length < 0 or length % hop_size:
            raise ValueError("Delay must be nonnegative and divisible by hop size")
        self.buffer = np.zeros(length, dtype=np.float64)
        self.hop_size = hop_size

    def reset(self) -> None:
        self.buffer.fill(0)

    def process(self, samples: NDArray[np.float64]) -> NDArray[np.float64]:
        if samples.shape != (self.hop_size,):
            raise ValueError("Expected one hop")
        if not self.buffer.size:
            return samples.copy()
        combined = np.concatenate((self.buffer, samples))
        result = combined[: self.hop_size].copy()
        self.buffer[:] = combined[self.hop_size :]
        return result


class ReferenceBlocker:
    """Subtract an estimated voice transfer function from the reference STFT."""

    def __init__(self, fft_size: int, hop_size: int) -> None:
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.primary_history = np.zeros(fft_size, dtype=np.float64)
        self.synthesis = StreamingSTFT(fft_size, hop_size)
        self.transfer: NDArray[np.complex128] | None = None

    def set_profile(self, profile: AcousticProfile | None) -> None:
        if profile is not None and (
            profile.fft_size != self.fft_size or profile.hop_size != self.hop_size
        ):
            raise ValueError("Calibration STFT settings do not match the processing engine")
        if profile is None:
            self.transfer = None
        else:
            confidence = np.clip((np.asarray(profile.coherence) - 0.2) / 0.6, 0, 1)
            self.transfer = profile.transfer() * confidence
        self.reset()

    def reset(self) -> None:
        self.primary_history.fill(0)
        self.synthesis.reset()

    def process(
        self, primary: NDArray[np.float64], reference: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if primary.shape != (self.hop_size,) or reference.shape != primary.shape:
            raise ValueError("Expected equal mono hops")
        hop = self.hop_size
        self.primary_history[:-hop] = self.primary_history[hop:]
        self.primary_history[-hop:] = primary
        voice_spectrum = np.fft.rfft(self.primary_history * self.synthesis.window)
        transfer = self.transfer
        if transfer is None:
            return self.synthesis.process(reference, lambda spectrum: spectrum)
        return self.synthesis.process(
            reference, lambda spectrum: spectrum - transfer * voice_spectrum
        )


class FullSNIProcessor:
    """Two-stage spatial ANC plus residual spectral filtering.

    The caller provides synchronized channels. The blocker has one STFT
    latency and the residual suppressor has another, both explicitly exposed.
    """

    def __init__(self, config: SNIConfig) -> None:
        self.config = config
        self.blocker = ReferenceBlocker(config.fft_size, config.hop_size)
        self.primary_delay = DelayLine(config.fft_size - config.hop_size, config.hop_size)
        self.adaptive = AdaptiveFilter(
            config.filter_length,
            mode="nlms",
            rate=config.adaptation_rate,
            epsilon=config.regularization,
            leakage=config.leakage,
        )
        self.spectral_stft = StreamingSTFT(config.fft_size, config.hop_size)
        self.spectral = SpectralSuppressor(config.fft_size // 2 + 1)
        self.noise_delay = DelayLine(config.fft_size - config.hop_size, config.hop_size)
        self.last_noise = np.zeros(config.hop_size, dtype=np.float64)
        self.last_reference = np.zeros(config.hop_size, dtype=np.float64)
        self.last_adaptive_output = np.zeros(config.hop_size, dtype=np.float64)

    @property
    def latency_samples(self) -> int:
        return 2 * (self.config.fft_size - self.config.hop_size)

    @property
    def spatial_latency_samples(self) -> int:
        return self.config.fft_size - self.config.hop_size

    def set_profile(self, profile: AcousticProfile | None) -> None:
        if profile is not None and profile.sample_rate != self.config.sample_rate:
            raise ValueError("Calibration sample rate does not match")
        self.blocker.set_profile(profile)
        self.reset()

    def reset(self) -> None:
        self.blocker.reset()
        self.primary_delay.reset()
        self.adaptive.reset()
        self.spectral_stft.reset()
        self.spectral.reset()
        self.noise_delay.reset()
        self.last_noise.fill(0)
        self.last_reference.fill(0)
        self.last_adaptive_output.fill(0)

    def process(
        self,
        primary: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        speech_confidence: float,
        strength: float | None = None,
    ) -> NDArray[np.float64]:
        adaptive_output = self.process_spatial(
            primary, reference, speech_confidence=speech_confidence, strength=strength
        )
        self.last_noise[:] = self.noise_delay.process(self.last_noise)
        applied_strength = (self.config.suppression_strength if strength is None else strength) * (
            1 - speech_confidence
        )
        return self.spectral_stft.process(
            adaptive_output,
            lambda spectrum: (
                (1 - applied_strength) * spectrum
                + applied_strength
                * self.spectral.process(spectrum, speech_present=speech_confidence >= 0.5)
            ),
        )

    def process_spatial(
        self,
        primary: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        speech_confidence: float,
        strength: float | None = None,
    ) -> NDArray[np.float64]:
        """Voice-blocked reference and adaptive cancellation, before residual filtering."""
        if primary.shape != (self.config.hop_size,) or reference.shape != primary.shape:
            raise ValueError("Spatial processing requires one synchronized hop per call")
        noise_reference = self.blocker.process(primary, reference)
        self.last_reference[:] = noise_reference
        delayed_primary = self.primary_delay.process(primary)
        strength = (self.config.suppression_strength if strength is None else strength) * (
            1 - speech_confidence
        )
        adaptive = self.adaptive.process(
            delayed_primary,
            noise_reference,
            update=speech_confidence < 0.5,
            strength=strength,
        )
        self.last_noise[:] = adaptive.estimated_noise
        self.last_adaptive_output[:] = adaptive.output
        return adaptive.output

    def flush_spatial(self) -> NDArray[np.float64]:
        tail = [
            self.process_spatial(
                np.zeros(self.config.hop_size),
                np.zeros(self.config.hop_size),
                speech_confidence=1.0,
            )
            for _ in range(self.spatial_latency_samples // self.config.hop_size)
        ]
        self.reset()
        return np.concatenate(tail)

    def flush(self) -> NDArray[np.float64]:
        tail = [
            self.process(
                np.zeros(self.config.hop_size),
                np.zeros(self.config.hop_size),
                speech_confidence=1.0,
                strength=self.config.suppression_strength,
            )
            for _ in range(self.latency_samples // self.config.hop_size)
        ]
        self.reset()
        return np.concatenate(tail)
