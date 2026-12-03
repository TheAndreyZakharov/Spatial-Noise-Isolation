"""Stateful streaming processing shared by the UI, CLI and offline workflows."""

import json
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import AcousticProfile
from .config import SNIConfig
from .dsp.adaptive import AdaptiveFilter
from .dsp.analysis import dbfs
from .dsp.fdaf import PartitionedFDAF
from .dsp.spatial import DelayLine, FullSNIProcessor
from .dsp.spectral import SpectralSuppressor
from .dsp.stft import StreamingSTFT
from .dsp.voice_activity import VoiceActivityDetector


@dataclass(frozen=True, slots=True)
class SNIState:
    processed_samples: int
    speech_confidence: float
    primary_dbfs: float
    reference_dbfs: float
    output_dbfs: float
    estimated_noise_dbfs: float
    mode: str


class SNIEngine:
    """Process synchronized mono blocks without opening audio devices.

    Voice activity is a level, periodicity, and flatness heuristic. It does not
    identify the speaker and is not a calibrated speech probability.
    """

    def __init__(self, config: SNIConfig | None = None):
        self.config = config or SNIConfig()
        self._filter = self._new_filter()
        self._fdaf = PartitionedFDAF(
            self.config.block_size,
            self.config.filter_length,
            self.config.adaptation_rate,
            self.config.regularization,
        )
        self._stft = StreamingSTFT(self.config.fft_size, self.config.hop_size)
        self._spectral = SpectralSuppressor(
            self.config.fft_size // 2 + 1,
            mode="spectral-subtraction" if self.config.mode == "spectral-subtraction" else "wiener",
        )
        self._full = FullSNIProcessor(self.config)
        self._vad = VoiceActivityDetector(
            self.config.sample_rate, relative_threshold_db=self.config.voice_threshold_db
        )
        self._profile: AcousticProfile | None = None
        self._processed_samples = 0
        self._state = SNIState(
            0, 0.0, float("-inf"), float("-inf"), float("-inf"), float("-inf"), self.config.mode
        )
        self._last_estimate: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._aligned_primary: NDArray[np.float32] = np.empty(0, dtype=np.float32)
        self._removed: NDArray[np.float32] = np.empty(0, dtype=np.float32)
        self._comparison_delay = DelayLine(self.latency_samples, self.config.block_size)
        self._strength_target = self.config.suppression_strength
        self._strength_current = self.config.suppression_strength
        self._processing_times_ns: deque[int] = deque(maxlen=4096)
        self._total_processing_ns = 0
        self.last_block_ms = 0.0

    def _new_filter(self) -> AdaptiveFilter:
        cfg = self.config
        return AdaptiveFilter(
            cfg.filter_length,
            mode=cfg.mode if cfg.mode in ("lms", "nlms", "leaky-nlms") else "nlms",
            rate=cfg.adaptation_rate,
            epsilon=cfg.regularization,
            leakage=cfg.leakage,
        )

    @property
    def latency_samples(self) -> int:
        if self.config.mode == "full-sni":
            return self._full.latency_samples
        if self.config.mode == "spatial-reference":
            return self._full.spatial_latency_samples
        return (
            self._stft.latency_samples
            if self.config.mode in ("wiener", "spectral-subtraction")
            else 0
        )

    @property
    def requires_fixed_block(self) -> bool:
        return self.config.mode in (
            "fdaf",
            "wiener",
            "spectral-subtraction",
            "spatial-reference",
            "full-sni",
        )

    def process(self, primary_audio: ArrayLike, reference_audio: ArrayLike) -> NDArray[np.float32]:
        started_ns = time.perf_counter_ns()
        self._strength_current += 0.25 * (self._strength_target - self._strength_current)
        primary = np.asarray(primary_audio, dtype=np.float64)
        reference = np.asarray(reference_audio, dtype=np.float64)
        if primary.ndim != 1 or reference.shape != primary.shape or not primary.size:
            raise ValueError("Expected equal nonempty mono blocks")
        if not np.all(np.isfinite(primary)) or not np.all(np.isfinite(reference)):
            raise ValueError("Audio blocks must contain only finite samples")
        confidence = self._vad.process(primary, reference) if self.config.voice_protection else 0.0
        speech = confidence >= 0.5

        if self.config.mode == "bypass":
            output = primary.copy()
            self._last_estimate = np.zeros_like(primary)
        elif self.config.mode == "manual-subtraction":
            estimate = self.config.reference_gain * reference
            self._last_estimate = estimate.copy()
            output = primary - self._strength_current * (1 - confidence) * estimate
        elif self.config.mode == "spatial-reference":
            if self._profile is None:
                raise ValueError("Spatial reference requires a clean-voice calibration profile")
            output = self._full.process_spatial(
                primary, reference, speech_confidence=confidence, strength=self._strength_current
            )
            self._last_estimate = self._full.last_noise.copy()
        elif self.config.mode == "full-sni":
            if self._profile is None:
                raise ValueError("Full SNI requires a clean-voice calibration profile")
            output = self._full.process(
                primary, reference, speech_confidence=confidence, strength=self._strength_current
            )
            self._last_estimate = self._full.last_noise.copy()
        elif self.config.mode == "fdaf":
            result = self._fdaf.process(
                primary,
                reference,
                update=not speech,
                strength=self._strength_current * (1 - confidence),
            )
            output = result.output
            self._last_estimate = result.estimated_noise
        elif self.config.mode in ("wiener", "spectral-subtraction"):
            if primary.size != self.config.hop_size:
                raise ValueError("Spectral modes require one STFT hop per call")
            output = self._stft.process(
                primary,
                lambda spectrum: (
                    (1 - self._strength_current) * spectrum
                    + self._strength_current
                    * self._spectral.process(spectrum, speech_present=speech)
                ),
            )
            self._last_estimate = np.zeros_like(primary)
        else:
            result = self._filter.process(
                primary,
                reference,
                update=not speech,
                strength=self._strength_current * (1 - confidence),
            )
            output = result.output
            self._last_estimate = result.estimated_noise
        if not np.all(np.isfinite(output)):
            raise FloatingPointError("Processing produced non-finite samples")
        output = np.clip(output, -1.0, 1.0)
        self._processed_samples += primary.size
        self._state = SNIState(
            self._processed_samples,
            confidence,
            dbfs(primary),
            dbfs(reference),
            dbfs(output),
            dbfs(self._last_estimate),
            self.config.mode,
        )
        processed_float32 = output.astype(np.float32)
        delayed_primary = (
            self._comparison_delay.process(primary) if self.latency_samples else primary
        )
        self._aligned_primary = delayed_primary.astype(np.float32)
        self._removed = self._aligned_primary - processed_float32
        elapsed_ns = time.perf_counter_ns() - started_ns
        self._processing_times_ns.append(elapsed_ns)
        self._total_processing_ns += elapsed_ns
        self.last_block_ms = elapsed_ns / 1_000_000
        return processed_float32

    def reset(self) -> None:
        self._filter.reset()
        self._fdaf.reset()
        self._stft.reset()
        self._spectral.reset()
        self._full.reset()
        self._vad.reset()
        self._processed_samples = 0
        self._last_estimate = np.empty(0, dtype=np.float64)
        self._aligned_primary = np.empty(0, dtype=np.float32)
        self._removed = np.empty(0, dtype=np.float32)
        self._comparison_delay.reset()
        self._processing_times_ns.clear()
        self._total_processing_ns = 0
        self.last_block_ms = 0.0
        self._strength_current = self._strength_target
        self._state = SNIState(
            0, 0.0, float("-inf"), float("-inf"), float("-inf"), float("-inf"), self.config.mode
        )

    def configure(self, config: SNIConfig) -> None:
        self.config = config
        self._filter = self._new_filter()
        self._fdaf = PartitionedFDAF(
            config.block_size, config.filter_length, config.adaptation_rate, config.regularization
        )
        self._stft = StreamingSTFT(config.fft_size, config.hop_size)
        self._spectral = SpectralSuppressor(
            config.fft_size // 2 + 1,
            mode="spectral-subtraction" if config.mode == "spectral-subtraction" else "wiener",
        )
        self._full = FullSNIProcessor(config)
        self._vad = VoiceActivityDetector(
            config.sample_rate, relative_threshold_db=config.voice_threshold_db
        )
        self._profile = None
        self._comparison_delay = DelayLine(self.latency_samples, self.config.block_size)
        self._strength_target = config.suppression_strength
        self.reset()

    def set_suppression_strength(self, strength: float) -> None:
        """Update suppression at a block boundary without clearing learned DSP state."""
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("suppression_strength must be finite and in [0, 1]")
        self._strength_target = float(strength)

    def load_calibration(self, profile: AcousticProfile) -> None:
        self._full.set_profile(profile)
        self._profile = profile

    def export_calibration(self) -> AcousticProfile:
        if self._profile is None:
            raise ValueError("No calibration profile is loaded")
        return self._profile

    def get_state(self) -> SNIState:
        return self._state

    def get_metrics(self) -> dict[str, float | int]:
        times = np.asarray(self._processing_times_ns, dtype=np.float64) / 1_000_000
        duration_ns = self._processed_samples * 1_000_000_000 / self.config.sample_rate
        return {
            "processed_samples": self._state.processed_samples,
            "speech_confidence": self._state.speech_confidence,
            "primary_dbfs": self._state.primary_dbfs,
            "reference_dbfs": self._state.reference_dbfs,
            "output_dbfs": self._state.output_dbfs,
            "processing_ms_p50": float(np.percentile(times, 50)) if times.size else 0.0,
            "processing_ms_p95": float(np.percentile(times, 95)) if times.size else 0.0,
            "processing_ms_p99": float(np.percentile(times, 99)) if times.size else 0.0,
            "processing_ms_max": float(times.max()) if times.size else 0.0,
            "real_time_factor": self._total_processing_ns / duration_ns if duration_ns else 0.0,
            "suppression_strength_applied": self._strength_current,
            "suppression_strength_target": self._strength_target,
        }

    def get_diagnostics(self) -> dict[str, float | str | int]:
        if self.config.mode == "fdaf":
            filter_norm = float(np.linalg.norm(self._fdaf.weights))
        elif self.config.mode in ("full-sni", "spatial-reference"):
            filter_norm = float(np.linalg.norm(self._full.adaptive.weights))
        else:
            filter_norm = float(np.linalg.norm(self._filter.weights))
        return {
            "mode": self.config.mode,
            "filter_norm": filter_norm,
            "estimated_noise_dbfs": self._state.estimated_noise_dbfs,
            "calibrated": str(self._profile is not None),
            "latency_samples": self.latency_samples,
        }

    def _checkpoint_arrays(self) -> dict[str, np.ndarray]:
        full = self._full
        return {
            "filter_weights": self._filter.weights,
            "filter_history": self._filter.history,
            "fdaf_weights": self._fdaf.weights,
            "fdaf_input_spectra": self._fdaf.input_spectra,
            "fdaf_previous": self._fdaf.previous,
            "stft_analysis": self._stft.analysis,
            "stft_synthesis": self._stft.synthesis,
            "stft_normalizer": self._stft.normalizer,
            "spectral_noise_power": self._spectral.noise_power,
            "spectral_last_gain": self._spectral.last_gain,
            "full_blocker_primary_history": full.blocker.primary_history,
            "full_blocker_stft_analysis": full.blocker.synthesis.analysis,
            "full_blocker_stft_synthesis": full.blocker.synthesis.synthesis,
            "full_blocker_stft_normalizer": full.blocker.synthesis.normalizer,
            "full_primary_delay": full.primary_delay.buffer,
            "full_adaptive_weights": full.adaptive.weights,
            "full_adaptive_history": full.adaptive.history,
            "full_stft_analysis": full.spectral_stft.analysis,
            "full_stft_synthesis": full.spectral_stft.synthesis,
            "full_stft_normalizer": full.spectral_stft.normalizer,
            "full_spectral_noise_power": full.spectral.noise_power,
            "full_spectral_last_gain": full.spectral.last_gain,
            "full_noise_delay": full.noise_delay.buffer,
            "vad_history": self._vad.history,
            "comparison_delay": self._comparison_delay.buffer,
        }

    def export_checkpoint(self) -> dict[str, np.ndarray]:
        """Copy numerical DSP state for exact continuation at a block boundary."""
        result = {key: value.copy() for key, value in self._checkpoint_arrays().items()}
        result.update(
            {
                "checkpoint_version": np.asarray(1, dtype=np.int64),
                "configuration": np.asarray(json.dumps(asdict(self.config), sort_keys=True)),
                "processed_samples": np.asarray(self._processed_samples, dtype=np.int64),
                "strength_current": np.asarray(self._strength_current, dtype=np.float64),
                "strength_target": np.asarray(self._strength_target, dtype=np.float64),
                "vad_confidence": np.asarray(self._vad.confidence, dtype=np.float64),
                "spectral_has_noise": np.asarray(self._spectral.has_noise_estimate),
                "full_spectral_has_noise": np.asarray(self._full.spectral.has_noise_estimate),
            }
        )
        return result

    def import_checkpoint(self, state: Mapping[str, np.ndarray]) -> None:
        """Restore a trusted, validated checkpoint with the same DSP configuration."""
        if self.config.mode in ("spatial-reference", "full-sni") and self._profile is None:
            raise ValueError("Load the calibration profile before restoring spatial state")
        arrays = self._checkpoint_arrays()
        scalar_keys = {
            "checkpoint_version",
            "configuration",
            "processed_samples",
            "strength_current",
            "strength_target",
            "vad_confidence",
            "spectral_has_noise",
            "full_spectral_has_noise",
        }
        if set(state) != set(arrays) | scalar_keys:
            raise ValueError("Checkpoint fields do not match the engine")

        def scalar(name: str) -> object:
            value = np.asarray(state[name])
            if value.shape != () or value.dtype.kind == "O":
                raise ValueError(f"Invalid checkpoint scalar: {name}")
            return value.item()

        if scalar("checkpoint_version") != 1:
            raise ValueError("Unsupported checkpoint version")
        if scalar("configuration") != json.dumps(asdict(self.config), sort_keys=True):
            raise ValueError("Checkpoint configuration does not match")
        processed = scalar("processed_samples")
        strength_current = scalar("strength_current")
        strength_target = scalar("strength_target")
        vad_confidence = scalar("vad_confidence")
        spectral_has_noise = scalar("spectral_has_noise")
        full_spectral_has_noise = scalar("full_spectral_has_noise")
        if type(processed) is not int or processed < 0:
            raise ValueError("Invalid checkpoint sample count")
        for value in (strength_current, strength_target, vad_confidence):
            if not isinstance(value, float) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid checkpoint strength or VAD confidence")
        if type(spectral_has_noise) is not bool or type(full_spectral_has_noise) is not bool:
            raise ValueError("Invalid checkpoint spectral state")
        validated = {}
        for name, target in arrays.items():
            value = np.asarray(state[name])
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Invalid checkpoint array: {name}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Non-finite checkpoint array: {name}")
            validated[name] = value.copy()
        for name, target in arrays.items():
            target[:] = validated[name]
        self._processed_samples = processed
        self._strength_current = cast(float, strength_current)
        self._strength_target = cast(float, strength_target)
        self._vad.confidence = cast(float, vad_confidence)
        self._spectral.has_noise_estimate = spectral_has_noise
        self._full.spectral.has_noise_estimate = full_spectral_has_noise
        self._state = SNIState(
            processed, cast(float, vad_confidence), float("-inf"), float("-inf"), float("-inf"),
            float("-inf"), self.config.mode,
        )
        self._last_estimate = np.empty(0, dtype=np.float64)
        self._aligned_primary = np.empty(0, dtype=np.float32)
        self._removed = np.empty(0, dtype=np.float32)
        self._processing_times_ns.clear()
        self._total_processing_ns = 0
        self.last_block_ms = 0.0

    def get_last_estimated_noise(self) -> NDArray[np.float64]:
        return self._last_estimate.copy()

    def get_last_processed_reference(self) -> NDArray[np.float32]:
        """Voice-reduced reference from spatial modes; empty for other modes."""
        if self.config.mode in ("spatial-reference", "full-sni"):
            return self._full.last_reference.astype(np.float32).copy()
        return np.empty(0, dtype=np.float32)

    def get_last_adaptive_output(self) -> NDArray[np.float32]:
        """Output before residual spectral filtering in spatial modes."""
        if self.config.mode in ("spatial-reference", "full-sni"):
            return self._full.last_adaptive_output.astype(np.float32).copy()
        return np.empty(0, dtype=np.float32)

    def get_last_aligned_primary(self) -> NDArray[np.float32]:
        """Primary block delayed to the processed output timeline."""
        return self._aligned_primary.copy()

    def get_last_removed(self) -> NDArray[np.float32]:
        """Aligned primary minus processed output, without gain matching."""
        return self._removed.copy()

    def get_filter_taps(self) -> NDArray[np.float32]:
        """Current FIR coefficients in chronological order, when applicable."""
        if self.config.mode == "fdaf":
            block = self.config.block_size
            taps = np.concatenate(
                [np.fft.irfft(partition, n=2 * block)[:block] for partition in self._fdaf.weights]
            )
            return taps[: self.config.filter_length].astype(np.float32)
        if self.config.mode in ("spatial-reference", "full-sni"):
            return self._full.adaptive.weights.astype(np.float32).copy()
        if self.config.mode in ("lms", "nlms", "leaky-nlms"):
            return self._filter.weights.astype(np.float32).copy()
        return np.empty(0, dtype=np.float32)

    def get_spectral_gain(self) -> NDArray[np.float32]:
        """Most recently applied frequency mask, including suppression strength."""
        if self.config.mode in ("wiener", "spectral-subtraction"):
            strength = self._strength_current
            gain = self._spectral.last_gain
        elif self.config.mode == "full-sni":
            strength = self._strength_current * (1 - self._state.speech_confidence)
            gain = self._full.spectral.last_gain
        else:
            return np.empty(0, dtype=np.float32)
        return ((1 - strength) + strength * gain).astype(np.float32)

    def flush(self) -> NDArray[np.float32]:
        if self.config.mode == "full-sni":
            return self._full.flush().astype(np.float32)
        if self.config.mode == "spatial-reference":
            return self._full.flush_spatial().astype(np.float32)
        if self.config.mode in ("wiener", "spectral-subtraction"):
            return self._stft.flush(
                lambda spectrum: self._spectral.process(spectrum, speech_present=True)
            ).astype(np.float32)
        return np.empty(0, dtype=np.float32)
