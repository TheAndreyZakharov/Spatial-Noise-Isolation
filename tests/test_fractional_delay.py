import numpy as np
import pytest

from spatial_noise_isolation.dsp.fractional_delay import (
    FractionalDelayLine,
    VariableFractionalDelayLine,
)


def test_variable_delay_change_avoids_impulsive_step_on_tone() -> None:
    sample_rate = 48_000
    time = np.arange(8192) / sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 440 * time)
    line = VariableFractionalDelayLine(0, 1440)
    line.process(tone[:4096])
    line.set_delay(400.5, transition_samples=1024)
    output = line.process(tone[4096:])
    assert np.max(np.abs(np.diff(output[:2048]))) < 0.06
    assert line.delay == 400.5


def test_fractional_delay_preserves_known_sine_phase_across_blocks() -> None:
    sample_rate = 48_000
    delay = 12.5
    time = np.arange(4096)
    source = np.sin(2 * np.pi * 1000 * time / sample_rate)
    processor = FractionalDelayLine(delay)
    output = np.concatenate([processor.process(source[:1500]), processor.process(source[1500:])])
    expected = np.sin(2 * np.pi * 1000 * (time - delay) / sample_rate)
    np.testing.assert_allclose(output[100:], expected[100:], atol=2e-4)


def test_fractional_delay_zero_and_invalid() -> None:
    source = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(FractionalDelayLine(0).process(source), source)
    with pytest.raises(ValueError):
        FractionalDelayLine(float("nan"))
