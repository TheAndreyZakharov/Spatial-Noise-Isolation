"""Causal adaptive filters for two microphone streams."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class AdaptiveResult:
    output: NDArray[np.float64]
    estimated_noise: NDArray[np.float64]


class AdaptiveFilter:
    """Sample-wise LMS/NLMS with persistent state across blocks.

    The primary and reference blocks must already be synchronized. Updates are
    gated independently of applying the current noise estimate. This is a
    comparison baseline; speech protection is handled by the caller.
    """

    def __init__(self, length: int, *, mode: str, rate: float, epsilon: float, leakage: float):
        if length < 1 or mode not in ("lms", "nlms", "leaky-nlms"):
            raise ValueError("Invalid adaptive filter")
        self.length = length
        self.mode = mode
        self.rate = rate
        self.epsilon = epsilon
        self.leakage = leakage
        self.weights = np.zeros(length, dtype=np.float64)
        self.history = np.zeros(length, dtype=np.float64)

    def reset(self) -> None:
        self.weights.fill(0)
        self.history.fill(0)

    def process(
        self,
        primary: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        update: bool,
        strength: float,
    ) -> AdaptiveResult:
        if primary.shape != reference.shape or primary.ndim != 1:
            raise ValueError("Expected matching mono blocks")
        output = np.empty_like(primary)
        estimated = np.empty_like(primary)
        for i, (desired, sample) in enumerate(zip(primary, reference, strict=True)):
            self.history[1:] = self.history[:-1]
            self.history[0] = sample
            noise = float(np.dot(self.weights, self.history))
            error = desired - noise
            estimated[i] = noise
            output[i] = desired - strength * noise
            if update:
                step = self.rate
                if self.mode != "lms":
                    step /= self.epsilon + float(np.dot(self.history, self.history))
                if self.mode == "leaky-nlms":
                    self.weights *= 1.0 - self.leakage
                self.weights += step * error * self.history
                if not np.all(np.isfinite(self.weights)) or np.linalg.norm(self.weights) > 1e6:
                    self.reset()
                    raise FloatingPointError("Adaptive filter diverged")
        return AdaptiveResult(output, estimated)
