import numpy as np
import pytest

from spatial_noise_isolation.dsp.spectral import SpectralSuppressor


@pytest.mark.parametrize("mode", ["wiener", "spectral-subtraction"])
def test_spectral_gain_is_bounded_and_freezes_noise_on_speech(mode: str) -> None:
    processor = SpectralSuppressor(5, mode=mode, floor=0.1)
    frame = np.ones(5, dtype=np.complex128)
    np.testing.assert_array_equal(processor.process(frame, speech_present=True), frame)
    processor.process(frame, speech_present=False)
    estimate = processor.noise_power.copy()
    processed = processor.process(2 * frame, speech_present=True)
    np.testing.assert_array_equal(processor.noise_power, estimate)
    assert np.all(np.abs(processed) <= 2)
    assert np.all(processor.last_gain >= 0.1)
    assert np.all(processor.last_gain <= 1)


def test_spectral_rejects_invalid_frames() -> None:
    processor = SpectralSuppressor(5)
    with pytest.raises(ValueError):
        processor.process(np.ones(4), speech_present=False)
