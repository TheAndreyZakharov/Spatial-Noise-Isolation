"""Timestamp alignment and clock-rate bridging for independent input devices."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def capture_time_on_host_clock(
    callback_arrival_time: float,
    adc_time: float | None,
    stream_callback_time: float | None,
    frames: int,
    sample_rate: int,
) -> float:
    """Map a stream-relative ADC timestamp onto the shared host monotonic clock."""
    if frames <= 0 or sample_rate <= 0 or not np.isfinite(callback_arrival_time):
        raise ValueError("Invalid callback timing data")
    if (
        adc_time is not None
        and stream_callback_time is not None
        and np.isfinite(adc_time)
        and np.isfinite(stream_callback_time)
    ):
        stream_latency = stream_callback_time - adc_time
        if 0 <= stream_latency <= 1:
            return callback_arrival_time - stream_latency
    return callback_arrival_time - frames / sample_rate


@dataclass(slots=True)
class TimedAudioChunk:
    samples: NDArray[np.float32]
    adc_time: float
    callback_time: float | None = None


class InputClock:
    """Anchor each hardware clock once; callback scheduling must not move audio time."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.last_time: float | None = None
        self.last_frames = 0
        self.offset: float | None = None
        self.corrections = 0

    def timestamp(
        self, arrival: float, adc: float | None, current: float | None, frames: int
    ) -> float:
        expected = (
            self.last_time + self.last_frames / self.sample_rate
            if self.last_time is not None
            else capture_time_on_host_clock(arrival, adc, current, frames, self.sample_rate)
        )
        if adc is not None and np.isfinite(adc) and adc > 0:
            offset = self.offset
            if offset is None:
                offset = expected - adc
            candidate = adc + offset
            if self.last_time is not None and (
                candidate <= self.last_time or abs(candidate - expected) > 0.25
            ):
                self.corrections += 1
                offset = expected - adc
                candidate = expected
            self.offset = offset
        else:
            candidate = expected
            self.offset = None
        self.last_time = candidate
        self.last_frames = frames
        return candidate


@dataclass(slots=True)
class PairedAudioBlock:
    samples: NDArray[np.float32]
    input_adc_time: float
    callback_time: float | None


class _ClockedBuffer:
    def __init__(self, sample_rate: int, capacity_samples: int):
        self.sample_rate = sample_rate
        self.capacity_samples = capacity_samples
        self.samples = np.empty(0, dtype=np.float32)
        self.first_index = 0
        self.next_index = 0
        self.observations: deque[tuple[float, float]] = deque(maxlen=64)
        self.slope = 1 / sample_rate
        self.intercept = 0.0

    def append(self, chunk: TimedAudioChunk) -> int:
        values = np.asarray(chunk.samples, dtype=np.float32)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("Input chunks must be nonempty finite mono samples")
        if not np.isfinite(chunk.adc_time):
            raise ValueError("Input chunk timestamp must be finite")
        start = self.next_index
        timestamp = float(chunk.adc_time)
        if self.observations and timestamp <= self.observations[-1][1]:
            # Preserve sample continuity if a backend repeats or resets its clock.
            timestamp = self.observations[-1][1] + (
                start - self.observations[-1][0]
            ) / self.sample_rate
        if self.observations:
            previous_index, previous_time = self.observations[-1]
            expected = previous_time + (start - previous_index) * self.slope
            if timestamp - expected > 2 / self.sample_rate:
                # A full callback queue can lose audio. Do not interpolate across that gap.
                start += round((timestamp - expected) * self.sample_rate)
                self.next_index = start
                self.first_index = start
                self.samples = np.empty(0, dtype=np.float32)
                self.observations.clear()
                self.slope = 1 / self.sample_rate
        self.observations.append((float(start), timestamp))
        self.next_index += values.size
        self.samples = np.concatenate((self.samples, values))
        if len(self.observations) >= 2:
            indices = np.asarray([item[0] for item in self.observations])
            times = np.asarray([item[1] for item in self.observations])
            slope, intercept = np.polyfit(indices, times, 1)
            nominal = 1 / self.sample_rate
            if np.isfinite(slope) and nominal * 0.99 <= slope <= nominal * 1.01:
                self.slope = float(slope)
                self.intercept = float(intercept)
        else:
            self.intercept = timestamp - start * self.slope
        excess = self.samples.size - self.capacity_samples
        if excess > 0:
            self.samples = self.samples[excess:].copy()
            self.first_index += excess
        return start

    def times_for_indices(self, indices: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.intercept + self.slope * indices

    def indices_for_times(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        return (times - self.intercept) / self.slope

    def sample_at_indices(self, indices: NDArray[np.float64]) -> NDArray[np.float32] | None:
        relative = indices - self.first_index
        if (
            relative.size == 0
            or relative[0] < -1e-4
            or relative[-1] > self.samples.size - 1 + 1e-4
        ):
            return None
        axis = np.arange(self.samples.size, dtype=np.float64)
        return np.interp(relative, axis, self.samples).astype(np.float32)


class IndependentInputPairer:
    """Resample the reference stream onto primary-device time using ADC timestamps."""

    def __init__(self, sample_rate: int, max_pending_blocks: int = 16):
        if sample_rate <= 0 or max_pending_blocks < 1:
            raise ValueError("Invalid independent-input pairing settings")
        capacity = sample_rate * 2
        self.primary = _ClockedBuffer(sample_rate, capacity)
        self.reference = _ClockedBuffer(sample_rate, capacity)
        self.pending_primary: deque[tuple[int, NDArray[np.float32], float | None]] = deque(
            maxlen=max_pending_blocks
        )
        self.dropped_primary_blocks = 0

    def push_primary(self, chunk: TimedAudioChunk) -> None:
        index = self.primary.append(chunk)
        if len(self.pending_primary) == self.pending_primary.maxlen:
            self.pending_primary.popleft()
            self.dropped_primary_blocks += 1
        self.pending_primary.append((index, chunk.samples.copy(), chunk.callback_time))

    def push_reference(self, chunk: TimedAudioChunk) -> None:
        self.reference.append(chunk)

    def pop(self) -> PairedAudioBlock | None:
        while self.pending_primary:
            start, primary, callback_time = self.pending_primary[0]
            primary_indices = np.arange(start, start + primary.size, dtype=np.float64)
            target_times = self.primary.times_for_indices(primary_indices)
            reference_indices = self.reference.indices_for_times(target_times)
            if reference_indices[-1] > self.reference.next_index - 1 + 1e-4:
                return None
            self.pending_primary.popleft()
            reference = self.reference.sample_at_indices(reference_indices)
            if reference is None:
                self.dropped_primary_blocks += 1
                continue
            paired = np.column_stack((primary, reference)).astype(np.float32, copy=False)
            return PairedAudioBlock(paired, float(target_times[0]), callback_time)
        return None
