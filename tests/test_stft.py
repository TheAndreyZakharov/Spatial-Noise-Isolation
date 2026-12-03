import numpy as np
import pytest

from spatial_noise_isolation.dsp.stft import StreamingSTFT


@pytest.mark.parametrize("fft_size,hop_size", [(256, 64), (1024, 256), (512, 256)])
def test_streaming_stft_identity_reconstruction(fft_size: int, hop_size: int) -> None:
    rng = np.random.default_rng(7)
    source = rng.normal(0, 0.2, 8192)
    transform = StreamingSTFT(fft_size, hop_size)
    output = np.concatenate(
        [
            transform.process(source[i : i + hop_size], lambda spectrum: spectrum)
            for i in range(0, len(source), hop_size)
        ]
        + [transform.flush()]
    )
    np.testing.assert_allclose(output[transform.latency_samples :], source, atol=1e-12)
    np.testing.assert_allclose(output[: transform.latency_samples], 0, atol=1e-12)


def test_stft_rejects_bad_hop() -> None:
    transform = StreamingSTFT(512, 128)
    with pytest.raises(ValueError):
        transform.process(np.zeros(100), lambda spectrum: spectrum)
