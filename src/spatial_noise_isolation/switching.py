"""Block-boundary DSP mode switching shared by live capture and session replay."""

import time
from dataclasses import replace

import numpy as np

from .calibration import AcousticProfile
from .config import Mode, SNIConfig
from .core import SNIEngine, SNIState
from .dsp.analysis import dbfs

TRANSITION_BLOCKS = 4


class ModeSwitchProcessor:
    """Crossfade two causal engines after a validated mode change.

    The new engine starts from fresh state. Both engines see identical input
    blocks during the transition, so the same events reproduce the output.
    """

    def __init__(
        self, engine: SNIEngine, profile: AcousticProfile | None = None,
        transition_blocks: int = TRANSITION_BLOCKS,
    ) -> None:
        if type(transition_blocks) is not int or not 1 <= transition_blocks <= 100:
            raise ValueError("transition_blocks must be an integer in [1, 100]")
        self.current = engine
        self.profile = profile
        self.transition_blocks = transition_blocks
        self.previous: SNIEngine | None = None
        self.transition_step = 0
        self.processed_samples = engine.get_state().processed_samples
        self.strength_target = float(engine.get_metrics()["suppression_strength_target"])
        self.last_block_ms = 0.0
        self._aligned = np.empty(0, dtype=np.float32)
        self._noise = np.empty(0, dtype=np.float64)
        self._removed = np.empty(0, dtype=np.float32)
        self._processed_reference = np.empty(0, dtype=np.float32)
        self._adaptive_output = np.empty(0, dtype=np.float32)
        self._state = engine.get_state()

    @property
    def config(self) -> SNIConfig:
        return self.current.config

    @property
    def requires_fixed_block(self) -> bool:
        return self.current.requires_fixed_block

    @property
    def latency_samples(self) -> int:
        return self.current.latency_samples

    @property
    def transition_active(self) -> bool:
        return self.previous is not None

    def switch_mode(self, mode: Mode) -> bool:
        """Start a four-block transition; return whether the mode changed."""
        if self.transition_active:
            raise RuntimeError("Wait for the current mode transition to finish")
        if mode == self.current.config.mode:
            return False
        config = self.current.config.updated(
            mode=mode, suppression_strength=self.strength_target
        )
        if mode in ("spatial-reference", "full-sni") and self.profile is None:
            raise ValueError("Spatial modes require a clean-voice calibration profile")
        next_engine = SNIEngine(config)
        if mode in ("spatial-reference", "full-sni"):
            assert self.profile is not None
            next_engine.load_calibration(self.profile)
        self.previous = self.current
        self.current = next_engine
        self.transition_step = 0
        return True

    def set_suppression_strength(self, value: float) -> None:
        self.current.set_suppression_strength(value)
        if self.previous is not None:
            self.previous.set_suppression_strength(value)
        self.strength_target = value

    @staticmethod
    def _mix(previous: np.ndarray, current: np.ndarray, weight: float) -> np.ndarray:
        if previous.size == 0 and current.size == 0:
            return np.empty(0, dtype=np.float32)
        if previous.size == 0:
            previous = np.zeros_like(current)
        if current.size == 0:
            current = np.zeros_like(previous)
        if previous.shape != current.shape:
            raise ValueError("Mode transition stages have different block lengths")
        return ((1 - weight) * previous + weight * current).astype(np.float32)

    def process(self, primary: np.ndarray, reference: np.ndarray) -> np.ndarray:
        started = time.perf_counter_ns()
        next_output = self.current.process(primary, reference)
        previous = self.previous
        if previous is None:
            output = next_output
            self._aligned = self.current.get_last_aligned_primary()
            self._noise = self.current.get_last_estimated_noise()
            self._processed_reference = self.current.get_last_processed_reference()
            self._adaptive_output = self.current.get_last_adaptive_output()
        else:
            old_output = previous.process(primary, reference)
            weight = (self.transition_step + 1) / self.transition_blocks
            output = self._mix(old_output, next_output, weight)
            self._aligned = self._mix(
                previous.get_last_aligned_primary(),
                self.current.get_last_aligned_primary(), weight,
            )
            self._noise = self._mix(
                previous.get_last_estimated_noise(),
                self.current.get_last_estimated_noise(), weight,
            ).astype(np.float64)
            self._processed_reference = self._mix(
                previous.get_last_processed_reference(),
                self.current.get_last_processed_reference(), weight,
            )
            self._adaptive_output = self._mix(
                previous.get_last_adaptive_output(),
                self.current.get_last_adaptive_output(), weight,
            )
            self.transition_step += 1
            if self.transition_step == self.transition_blocks:
                self.previous = None
                self.transition_step = 0
        self._removed = self._aligned - output
        self.processed_samples += len(primary)
        self._state = replace(
            self.current.get_state(),
            processed_samples=self.processed_samples,
            output_dbfs=dbfs(output),
            estimated_noise_dbfs=dbfs(self._noise),
        )
        self.last_block_ms = (time.perf_counter_ns() - started) / 1_000_000
        return output

    def get_state(self) -> SNIState:
        return self._state

    def get_last_aligned_primary(self) -> np.ndarray:
        return self._aligned.copy()

    def get_last_estimated_noise(self) -> np.ndarray:
        return self._noise.copy()

    def get_last_removed(self) -> np.ndarray:
        return self._removed.copy()

    def get_last_processed_reference(self) -> np.ndarray:
        return self._processed_reference.copy()

    def get_last_adaptive_output(self) -> np.ndarray:
        return self._adaptive_output.copy()

    def get_filter_taps(self) -> np.ndarray:
        return self.current.get_filter_taps()

    def get_spectral_gain(self) -> np.ndarray:
        return self.current.get_spectral_gain()

    def export_checkpoint(self) -> dict[str, np.ndarray]:
        if self.transition_active:
            raise RuntimeError("Cannot start a recording during a mode transition")
        return self.current.export_checkpoint()
