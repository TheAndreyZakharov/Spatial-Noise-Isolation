"""Causal streaming STFT and normalized weighted overlap-add synthesis."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


class StreamingSTFT:
    """Transform one hop per call with ``fft_size - hop_size`` samples latency.

    A square-root periodic Hann window is applied for analysis and synthesis.
    A running squared-window denominator makes identity reconstruction exact
    away from floating point error, including the start and end after flush.
    """

    def __init__(self, fft_size: int = 1024, hop_size: int = 256):
        if fft_size < 2 or hop_size < 1 or fft_size % hop_size:
            raise ValueError("fft_size must be divisible by hop_size")
        if hop_size > fft_size // 2:
            raise ValueError("hop_size must not exceed half of fft_size")
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.latency_samples = fft_size - hop_size
        self.window = np.sqrt(np.hanning(fft_size + 1)[:-1])
        self.analysis = np.zeros(fft_size, dtype=np.float64)
        self.synthesis = np.zeros(fft_size, dtype=np.float64)
        self.normalizer = np.zeros(fft_size, dtype=np.float64)

    def reset(self) -> None:
        self.analysis.fill(0)
        self.synthesis.fill(0)
        self.normalizer.fill(0)

    def process(
        self,
        samples: NDArray[np.float64],
        transform: Callable[[NDArray[np.complex128]], NDArray[np.complex128]],
    ) -> NDArray[np.float64]:
        values = np.asarray(samples, dtype=np.float64)
        if values.shape != (self.hop_size,) or not np.all(np.isfinite(values)):
            raise ValueError("Expected one finite mono hop")
        hop = self.hop_size
        self.analysis[:-hop] = self.analysis[hop:]
        self.analysis[-hop:] = values
        spectrum = np.fft.rfft(self.analysis * self.window)
        modified = transform(spectrum)
        if modified.shape != spectrum.shape or not np.all(np.isfinite(modified)):
            raise ValueError("Transform returned invalid spectrum")
        frame = np.fft.irfft(modified, n=self.fft_size) * self.window
        self.synthesis += frame
        self.normalizer += self.window**2
        output = np.divide(
            self.synthesis[:hop],
            self.normalizer[:hop],
            out=np.zeros(hop, dtype=np.float64),
            where=self.normalizer[:hop] > 1e-12,
        ).copy()
        self.synthesis[:-hop] = self.synthesis[hop:]
        self.synthesis[-hop:] = 0
        self.normalizer[:-hop] = self.normalizer[hop:]
        self.normalizer[-hop:] = 0
        return output

    def flush(
        self,
        transform: Callable[[NDArray[np.complex128]], NDArray[np.complex128]] | None = None,
    ) -> NDArray[np.float64]:
        """Emit the final delayed samples with the same transform, then reset."""
        apply = transform or (lambda spectrum: spectrum)
        count = self.latency_samples // self.hop_size
        tail = [self.process(np.zeros(self.hop_size), apply) for _ in range(count)]
        self.reset()
        return np.concatenate(tail)
