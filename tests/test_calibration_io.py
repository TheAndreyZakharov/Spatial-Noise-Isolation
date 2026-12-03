import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.calibration_io import calibrate_recording


def test_calibration_reads_only_selected_clean_excerpt(tmp_path) -> None:
    rng = np.random.default_rng(103)
    clean = rng.normal(0, 0.1, 48_000).astype(np.float32)
    primary = np.concatenate((np.zeros(48_000, dtype=np.float32), clean))
    reference = 0.3 * primary
    sf.write(tmp_path / "primary.wav", primary, 48_000, subtype="FLOAT")
    sf.write(tmp_path / "reference.wav", reference, 48_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="too low"):
        calibrate_recording(tmp_path, start_s=0, duration_s=1)
    profile = calibrate_recording(tmp_path, start_s=1, duration_s=1)
    assert profile.sample_rate == 48_000
    assert abs(profile.reference_lag_samples) < 0.1


def test_calibration_rejects_invalid_excerpt_and_mismatched_tracks(tmp_path) -> None:
    signal = np.ones(4096, dtype=np.float32) * 0.1
    sf.write(tmp_path / "primary.wav", signal, 48_000, subtype="FLOAT")
    sf.write(tmp_path / "reference.wav", signal, 44_100, subtype="FLOAT")
    with pytest.raises(ValueError, match="same rate"):
        calibrate_recording(tmp_path)
    with pytest.raises(ValueError, match="duration"):
        calibrate_recording(tmp_path, duration_s=31)
