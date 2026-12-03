"""Causal fractional-sample delay using four-point Lagrange interpolation."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


class FractionalDelayLine:
    """Delay a mono stream by a nonnegative, possibly fractional sample count.

    The interpolation uses only the current and three older samples. It is
    accurate for frequencies well below Nyquist; its magnitude response should
    be considered when calibrating very high frequencies.
    """

    def __init__(self, delay_samples: float) -> None:
        if not math.isfinite(delay_samples) or delay_samples < 0:
            raise ValueError("delay_samples must be finite and nonnegative")
        self.integer_delay = int(math.floor(delay_samples))
        self.fraction = delay_samples - self.integer_delay
        self.history = np.zeros(self.integer_delay + 4, dtype=np.float64)
        nodes = np.arange(4, dtype=np.float64)
        self.coefficients = np.array(
            [
                np.prod(
                    [(self.fraction - nodes[j]) / (nodes[k] - nodes[j]) for j in range(4) if j != k]
                )
                for k in range(4)
            ],
            dtype=np.float64,
        )

    def reset(self) -> None:
        self.history.fill(0)

    def process(self, samples: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Expected finite mono samples")
        result = np.empty_like(values)
        for index, sample in enumerate(values):
            self.history[1:] = self.history[:-1]
            self.history[0] = sample
            result[index] = np.dot(
                self.coefficients, self.history[self.integer_delay : self.integer_delay + 4]
            )
        return result


class VariableFractionalDelayLine:
    """Causal bounded delay with a sample-continuous crossfade on changes."""

    def __init__(self, delay_samples: float, max_delay_samples: int) -> None:
        if max_delay_samples < 0 or not math.isfinite(delay_samples):
            raise ValueError("Invalid variable delay")
        if not 0 <= delay_samples <= max_delay_samples:
            raise ValueError("Delay exceeds configured maximum")
        self.max_delay_samples = max_delay_samples
        self.history = np.zeros(max_delay_samples + 4, dtype=np.float64)
        self.delay = float(delay_samples)
        self.start_delay = float(delay_samples)
        self.target_delay = float(delay_samples)
        self.transition_remaining = 0
        self.transition_total = 0
        self.queued_delay: float | None = None

    @staticmethod
    def _weights(delay_samples: float) -> tuple[int, NDArray[np.float64]]:
        integer = int(math.floor(delay_samples))
        fraction = delay_samples - integer
        nodes = np.arange(4, dtype=np.float64)
        coefficients = np.array(
            [
                np.prod(
                    [(fraction - nodes[j]) / (nodes[k] - nodes[j]) for j in range(4) if j != k]
                )
                for k in range(4)
            ],
            dtype=np.float64,
        )
        return integer, coefficients

    def set_delay(self, delay_samples: float, transition_samples: int) -> None:
        if not math.isfinite(delay_samples) or not 0 <= delay_samples <= self.max_delay_samples:
            raise ValueError("Delay exceeds configured maximum")
        if transition_samples < 1:
            raise ValueError("Transition must contain at least one sample")
        if self.transition_remaining:
            self.queued_delay = float(delay_samples)
            return
        if delay_samples == self.delay:
            return
        self.start_delay = self.delay
        self.target_delay = float(delay_samples)
        self.transition_remaining = transition_samples
        self.transition_total = transition_samples

    def process(self, samples: ArrayLike) -> NDArray[np.float64]:
        values = np.asarray(samples, dtype=np.float64)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Expected finite mono samples")
        if not values.size:
            return values.copy()
        if not self.transition_remaining and self.delay == 0 and self.queued_delay is None:
            count = min(values.size, self.history.size)
            if count < self.history.size:
                self.history[count:] = self.history[:-count].copy()
            self.history[:count] = values[-count:][::-1]
            return values.copy()
        output = np.empty_like(values)
        old_index, old_coefficients = self._weights(self.start_delay)
        new_index, new_coefficients = self._weights(self.target_delay)
        for index, sample in enumerate(values):
            self.history[1:] = self.history[:-1]
            self.history[0] = sample
            new = float(np.dot(new_coefficients, self.history[new_index : new_index + 4]))
            if self.transition_remaining:
                old = float(np.dot(old_coefficients, self.history[old_index : old_index + 4]))
                progress = 1 - (self.transition_remaining - 1) / self.transition_total
                output[index] = (1 - progress) * old + progress * new
                self.transition_remaining -= 1
                if not self.transition_remaining:
                    self.delay = self.target_delay
                    self.start_delay = self.target_delay
            else:
                output[index] = new
        if not self.transition_remaining and self.queued_delay is not None:
            queued = self.queued_delay
            self.queued_delay = None
            self.set_delay(queued, max(1, self.transition_total))
        return output
