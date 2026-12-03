import numpy as np

from spatial_noise_isolation.audio.pairing import (
    IndependentInputPairer,
    InputClock,
    TimedAudioChunk,
    capture_time_on_host_clock,
)


def test_input_clock_ignores_callback_bursts_and_recovers_from_clock_reset() -> None:
    clock = InputClock(48_000)
    timestamps = []
    for index in range(100):
        # The GUI can delay callbacks and then allow them to run back to back.
        arrival = 20 + (index // 10) * 0.1 + (index % 10) * 0.00001
        adc = 3 + (index if index < 50 else index - 50) * 256 / 48_000
        timestamps.append(clock.timestamp(arrival, adc, adc + 0.005, 256))
    np.testing.assert_allclose(np.diff(timestamps), 256 / 48_000, atol=1e-10)
    assert clock.corrections == 1


def test_input_clock_without_hardware_timestamps_preserves_sample_time() -> None:
    clock = InputClock(48_000)
    first = clock.timestamp(20, None, None, 256)
    second = clock.timestamp(21, None, None, 256)
    assert abs(second - first - 256 / 48_000) < 1e-10


def test_pairer_survives_repeated_timestamps() -> None:
    pairer = IndependentInputPairer(48_000)
    samples = np.ones(256, dtype=np.float32)
    for _ in range(20):
        pairer.push_primary(TimedAudioChunk(samples, 3.0))
        pairer.push_reference(TimedAudioChunk(samples, 3.0))
        assert pairer.pop() is not None


def test_stream_relative_timebases_map_to_shared_host_time() -> None:
    first = capture_time_on_host_clock(20.0, 1.0, 1.01, 256, 48_000)
    second = capture_time_on_host_clock(30.0, 101.0, 101.01, 256, 48_000)
    assert abs(first - 19.99) < 1e-12
    assert abs(second - 29.99) < 1e-12
    assert (
        abs(
            capture_time_on_host_clock(40.0, None, None, 256, 48_000)
            - (40 - 256 / 48_000)
        )
        < 1e-12
    )


def test_independent_stream_pairer_aligns_offset_and_clock_rate() -> None:
    sample_rate = 48_000
    reference_rate = 48_012
    block_size = 256
    pairer = IndependentInputPairer(sample_rate)
    paired_blocks = []

    for block in range(100):
        primary_start = block * block_size
        primary_times = 5.0 + primary_start / sample_rate + np.arange(block_size) / sample_rate
        primary = np.sin(2 * np.pi * 700 * primary_times).astype(np.float32)
        reference_start = block * block_size
        reference_times = (
            5.0004
            + reference_start / reference_rate
            + np.arange(block_size) / reference_rate
        )
        reference = np.sin(2 * np.pi * 700 * reference_times).astype(np.float32)
        pairer.push_reference(
            TimedAudioChunk(reference, 5.0004 + reference_start / reference_rate)
        )
        pairer.push_primary(TimedAudioChunk(primary, 5.0 + primary_start / sample_rate))
        while (paired := pairer.pop()) is not None:
            paired_blocks.append(paired.samples)

    assert len(paired_blocks) > 80
    paired = np.concatenate(paired_blocks)
    assert np.corrcoef(paired[:, 0], paired[:, 1])[0, 1] > 0.999


def test_independent_stream_pairer_bounds_pending_primary_blocks() -> None:
    pairer = IndependentInputPairer(48_000, max_pending_blocks=2)
    for block in range(4):
        pairer.push_primary(
            TimedAudioChunk(
                np.zeros(256, dtype=np.float32),
                1 + block * 256 / 48_000,
            )
        )
    assert len(pairer.pending_primary) == 2
    assert pairer.dropped_primary_blocks == 2
