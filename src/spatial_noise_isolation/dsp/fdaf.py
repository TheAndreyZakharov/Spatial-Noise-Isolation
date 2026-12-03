"""Constrained partitioned-block frequency-domain adaptive filter."""

import numpy as np
from numpy.typing import NDArray

from .adaptive import AdaptiveResult


class PartitionedFDAF:
    """Overlap-save FIR with constrained frequency-domain NLMS updates.

    Each partition contains one processing block of FIR taps. The inverse FFT
    gradient is constrained to the first block before being transformed back,
    preventing circular convolution coefficients from leaking into the filter.
    """

    def __init__(self, block_size: int, filter_length: int, rate: float, epsilon: float):
        if block_size < 1 or filter_length < 1 or not 0 <= rate < 2 or epsilon <= 0:
            raise ValueError("Invalid FDAF settings")
        self.block_size = block_size
        self.partitions = (filter_length + block_size - 1) // block_size
        self.rate = rate
        self.epsilon = epsilon
        bins = block_size + 1
        self.weights = np.zeros((self.partitions, bins), dtype=np.complex128)
        self.input_spectra = np.zeros((self.partitions, bins), dtype=np.complex128)
        self.previous = np.zeros(block_size, dtype=np.float64)

    def reset(self) -> None:
        self.weights.fill(0)
        self.input_spectra.fill(0)
        self.previous.fill(0)

    def process(
        self,
        primary: NDArray[np.float64],
        reference: NDArray[np.float64],
        *,
        update: bool,
        strength: float,
    ) -> AdaptiveResult:
        block = self.block_size
        if primary.shape != (block,) or reference.shape != (block,):
            raise ValueError("FDAF requires one equal-sized block per call")
        if not np.all(np.isfinite(primary)) or not np.all(np.isfinite(reference)):
            raise ValueError("FDAF input must be finite")
        current = np.fft.rfft(np.concatenate((self.previous, reference)))
        self.input_spectra[1:] = self.input_spectra[:-1]
        self.input_spectra[0] = current
        self.previous[:] = reference
        estimate = np.fft.irfft(np.sum(self.weights * self.input_spectra, axis=0), n=2 * block)[
            block:
        ]
        error = primary - estimate
        output = primary - strength * estimate
        if update:
            error_spectrum = np.fft.rfft(np.pad(error, (block, 0)))
            norm = self.epsilon + np.sum(np.abs(self.input_spectra) ** 2, axis=0)
            for partition in range(self.partitions):
                gradient = np.fft.irfft(
                    np.conj(self.input_spectra[partition]) * error_spectrum / norm,
                    n=2 * block,
                )
                constrained = np.pad(gradient[:block], (0, block))
                self.weights[partition] += self.rate * np.fft.rfft(constrained)
            if not np.all(np.isfinite(self.weights)):
                self.reset()
                raise FloatingPointError("FDAF diverged")
        return AdaptiveResult(output, estimate)
