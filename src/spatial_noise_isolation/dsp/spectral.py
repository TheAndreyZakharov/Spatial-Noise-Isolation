"""Reference-aware residual spectral noise estimation and bounded gains."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

SpectralMode = Literal["wiener", "spectral-subtraction"]


class SpectralSuppressor:
    """Stateful gain calculator for a stream of STFT frames.

    Noise power is learned only on frames explicitly marked free of useful
    speech. If no such frame has been observed, the spectrum passes through.
    """

    def __init__(
        self,
        bins: int,
        *,
        mode: SpectralMode = "wiener",
        alpha: float = 0.92,
        floor: float = 0.08,
        over_subtraction: float = 1.2,
    ) -> None:
        if bins < 2 or mode not in ("wiener", "spectral-subtraction"):
            raise ValueError("Invalid spectral configuration")
        if not 0 <= alpha < 1 or not 0 <= floor <= 1 or over_subtraction < 0:
            raise ValueError("Invalid spectral parameters")
        self.mode = mode
        self.alpha = alpha
        self.floor = floor
        self.over_subtraction = over_subtraction
        self.noise_power = np.zeros(bins, dtype=np.float64)
        self.has_noise_estimate = False
        self.last_gain = np.ones(bins, dtype=np.float64)

    def reset(self) -> None:
        self.noise_power.fill(0)
        self.last_gain.fill(1)
        self.has_noise_estimate = False

    def process(
        self, spectrum: NDArray[np.complex128], *, speech_present: bool
    ) -> NDArray[np.complex128]:
        values = np.asarray(spectrum, dtype=np.complex128)
        if values.shape != self.noise_power.shape or not np.all(np.isfinite(values)):
            raise ValueError("Invalid spectral frame")
        power = np.abs(values) ** 2
        if not speech_present:
            if self.has_noise_estimate:
                self.noise_power *= self.alpha
                self.noise_power += (1 - self.alpha) * power
            else:
                self.noise_power[:] = power
                self.has_noise_estimate = True
        if not self.has_noise_estimate:
            self.last_gain.fill(1)
            return values.copy()
        epsilon = max(float(np.max(self.noise_power)), 1.0) * 1e-12
        speech_power = np.maximum(power - self.noise_power, 0)
        if self.mode == "wiener":
            gain = speech_power / (speech_power + self.noise_power + epsilon)
        else:
            gain = np.sqrt(
                np.maximum(power - self.over_subtraction * self.noise_power, 0) / (power + epsilon)
            )
        self.last_gain[:] = np.clip(gain, self.floor, 1)
        return values * self.last_gain
