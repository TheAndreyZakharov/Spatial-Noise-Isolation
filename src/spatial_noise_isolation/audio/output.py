"""Bounded mono-to-stereo output with slow clock-drift compensation."""

import threading

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray


class OutputSink:
    """Send mono DSP blocks to a stereo device without device I/O in the DSP thread.

    A bounded sample ring prevents unbounded latency with independent clocks.
    The output callback adjusts its read ratio by at most 0.5 percent using
    linear interpolation and buffer occupancy feedback. This is a pragmatic
    software clock bridge, not a hard real-time guarantee in Python.
    """

    def __init__(self, device: int, sample_rate: int, block_size: int, queue_blocks: int = 12):
        if sample_rate <= 0 or block_size <= 0 or queue_blocks < 2:
            raise ValueError("Invalid output settings")
        self.device = device
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._capacity = queue_blocks * block_size
        self._target_blocks = min(3, queue_blocks - 1)
        self._samples = np.zeros(self._capacity, dtype=np.float32)
        self._lock = threading.Lock()
        self._written = 0
        self._read = 0.0
        self._ratio = 1.0
        self._adaptive_enabled = False
        self._primed = False
        self.underflows = 0
        self.overflows = 0
        self.stream: sd.OutputStream | None = None

    def submit(self, mono: NDArray[np.float32]) -> None:
        if mono.shape != (self.block_size,) or not np.all(np.isfinite(mono)):
            raise ValueError("Output requires one finite mono block")
        with self._lock:
            if self._written + self.block_size - self._read > self._capacity:
                self._read = float(self._written + self.block_size - self._capacity)
                self.overflows += 1
            start = self._written % self._capacity
            first = min(self.block_size, self._capacity - start)
            self._samples[start : start + first] = mono[:first]
            if first < self.block_size:
                self._samples[: self.block_size - first] = mono[first:]
            self._written += self.block_size

    def render(self, outdata: NDArray[np.float32]) -> None:
        outdata.fill(0)
        if outdata.shape != (self.block_size, 2):
            self.underflows += 1
            return
        with self._lock:
            available = self._written - self._read
            if self._adaptive_enabled and not self._primed:
                if available < self._target_blocks * self.block_size:
                    return
                self._primed = True
            if available < self.block_size:
                self.underflows += 1
                return
            if self._adaptive_enabled:
                target = self._target_blocks * self.block_size
                desired = 1 + float(np.clip((available - target) * 0.015 / target, -0.005, 0.005))
                self._ratio += 0.1 * (desired - self._ratio)
            positions = self._read + np.arange(self.block_size) * self._ratio
            lower = np.floor(positions).astype(np.int64)
            last = self._written - 1
            lower = np.minimum(lower, last)
            upper = np.minimum(lower + 1, last)
            fraction = positions - lower
            mono = (
                self._samples[lower % self._capacity] * (1 - fraction)
                + self._samples[upper % self._capacity] * fraction
            ).astype(np.float32)
            self._read = min(self._read + self.block_size * self._ratio, float(self._written))
        outdata[:, 0] = mono
        outdata[:, 1] = mono

    @property
    def buffered_ms(self) -> float:
        with self._lock:
            return 1000 * (self._written - self._read) / self.sample_rate

    @property
    def correction_ppm(self) -> float:
        return (self._ratio - 1) * 1_000_000

    def start(self) -> None:
        sd.check_output_settings(
            device=self.device, channels=2, samplerate=self.sample_rate, dtype="float32"
        )

        def callback(
            outdata: NDArray[np.float32], frames: int, _time: object, status: object
        ) -> None:
            if status or frames != self.block_size:
                self.underflows += 1
            self.render(outdata)

        self.stream = sd.OutputStream(
            device=self.device,
            channels=2,
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            dtype="float32",
            callback=callback,
        )
        try:
            self._adaptive_enabled = True
            self.stream.start()
        except sd.PortAudioError:
            self._adaptive_enabled = False
            self.stream.close()
            self.stream = None
            raise

    def stop(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self._adaptive_enabled = False
