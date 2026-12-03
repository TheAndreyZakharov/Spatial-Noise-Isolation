import numpy as np
import pytest

from spatial_noise_isolation.audio.output import OutputSink


def test_output_sink_duplicates_mono_and_fills_silence() -> None:
    sink = OutputSink(0, 48_000, 4)
    mono = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    sink.submit(mono)
    stereo = np.full((4, 2), np.nan, dtype=np.float32)
    sink.render(stereo)
    np.testing.assert_array_equal(stereo[:, 0], mono)
    np.testing.assert_array_equal(stereo[:, 1], mono)
    sink.render(stereo)
    np.testing.assert_array_equal(stereo, 0)
    assert sink.underflows == 1


def test_output_sink_bounds_queue_and_drops_oldest() -> None:
    sink = OutputSink(0, 48_000, 4, queue_blocks=2)
    sink.submit(np.full(4, 1, dtype=np.float32))
    sink.submit(np.full(4, 2, dtype=np.float32))
    sink.submit(np.full(4, 3, dtype=np.float32))
    assert sink.overflows == 1
    stereo = np.zeros((4, 2), dtype=np.float32)
    sink.render(stereo)
    np.testing.assert_array_equal(stereo[:, 0], 2)


@pytest.mark.parametrize("source_faster", [True, False])
def test_clock_bridge_keeps_bounded_buffer_with_relative_drift(source_faster: bool) -> None:
    block = np.zeros(32, dtype=np.float32)
    sink = OutputSink(0, 48_000, 32, queue_blocks=12)
    sink._adaptive_enabled = True
    for _ in range(3):
        sink.submit(block)
    stereo = np.empty((32, 2), dtype=np.float32)
    for index in range(3000):
        if source_faster or index % 200:
            sink.submit(block)
        if source_faster and index % 200 == 0:
            sink.submit(block)
        sink.render(stereo)
    assert sink.underflows == 0
    assert sink.overflows == 0
    assert 0 < sink.buffered_ms < 12 * 32 * 1000 / 48_000
    assert np.sign(sink.correction_ppm) == (1 if source_faster else -1)
    np.testing.assert_array_equal(stereo, 0)
