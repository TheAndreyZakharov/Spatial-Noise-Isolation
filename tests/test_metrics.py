import numpy as np
import pytest

from spatial_noise_isolation.metrics import si_sdr_db, snr_db


def test_reference_metrics_known_values() -> None:
    clean = np.array([1.0, -1.0, 1.0, -1.0])
    noise = np.array([0.1, 0.1, -0.1, -0.1])
    assert snr_db(clean + noise, clean) == pytest.approx(20)
    assert si_sdr_db(clean + noise, clean) == pytest.approx(20)
    assert si_sdr_db(2 * clean, clean) == float("inf")


def test_reference_metrics_reject_unknown_or_silent_target() -> None:
    with pytest.raises(ValueError):
        snr_db(np.ones(3), np.zeros(3))
    with pytest.raises(ValueError):
        si_sdr_db(np.ones(3), np.ones(3))
