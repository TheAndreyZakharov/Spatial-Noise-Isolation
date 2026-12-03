import json

import numpy as np
import pytest

from spatial_noise_isolation.calibration import AcousticProfile, calibrate_voice
from spatial_noise_isolation.synchronization import align_causally, estimate_delay


def test_causal_alignment_known_positive_and_negative_lag() -> None:
    source = np.arange(10, dtype=float)
    delayed = np.pad(source[:-2], (2, 0))
    a, b = align_causally(source, delayed, 2)
    np.testing.assert_array_equal(a, b)
    a, b = align_causally(delayed, source, -2)
    np.testing.assert_array_equal(a, b)


def test_delay_estimate_and_transfer_profile_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(10)
    primary = rng.normal(0, 0.1, 8192)
    reference = 0.4 * np.pad(primary[:-7], (7, 0))
    delay = estimate_delay(primary, reference, 48_000)
    assert abs(delay.reference_lag_samples - 7) < 0.1
    profile = calibrate_voice(primary, reference, 48_000, 512, 128)
    assert isinstance(profile, AcousticProfile)
    assert len(profile.transfer_real) == 257
    assert np.median(profile.coherence) > 0.5
    assert profile.voice_band_coherence is not None
    assert profile.voice_band_coherence > 0.8
    assert profile.created_at_utc is not None
    assert profile.quality_flags == ()
    path = tmp_path / "profile.json"
    profile.save(path)
    assert AcousticProfile.load(path) == profile


def test_calibration_rejects_silence() -> None:
    with pytest.raises(ValueError):
        calibrate_voice(np.zeros(4096), np.zeros(4096), 48_000)


def test_calibration_rejects_silent_reference_and_flags_weak_one() -> None:
    rng = np.random.default_rng(161)
    primary = rng.normal(0, 0.1, 8192)
    with pytest.raises(ValueError, match="Reference voice level"):
        calibrate_voice(primary, np.zeros_like(primary), 48_000)
    profile = calibrate_voice(primary, primary * 0.02, 48_000)
    assert "weak_reference" in profile.quality_flags
    assert profile.primary_rms_dbfs is not None
    assert profile.reference_rms_dbfs is not None
    assert profile.primary_rms_dbfs - profile.reference_rms_dbfs > 30


def test_calibration_rejects_constant_signal_without_voice_band_energy() -> None:
    constant = np.full(8192, 0.1)
    with pytest.raises(ValueError, match="voice-band energy"):
        calibrate_voice(constant, constant, 48_000)


def test_calibration_flags_uncorrelated_reference() -> None:
    rng = np.random.default_rng(172)
    primary = rng.normal(0, 0.1, 8192)
    reference = rng.normal(0, 0.1, 8192)
    profile = calibrate_voice(primary, reference, 48_000)
    assert "low_voice_band_coherence" in profile.quality_flags


def test_legacy_profile_without_quality_fields_loads(tmp_path) -> None:
    rng = np.random.default_rng(170)
    primary = rng.normal(0, 0.1, 8192)
    profile = calibrate_voice(primary, primary * 0.3, 48_000)
    path = tmp_path / "profile.json"
    profile.save(path)
    data = json.loads(path.read_text())
    for name in (
        "created_at_utc",
        "primary_rms_dbfs",
        "reference_rms_dbfs",
        "primary_peak_dbfs",
        "reference_peak_dbfs",
        "voice_band_coherence",
        "quality_flags",
    ):
        data.pop(name)
    path.write_text(json.dumps(data))
    restored = AcousticProfile.load(path)
    assert restored.voice_band_coherence is None
    assert restored.quality_flags == ()


def test_profile_rejects_inconsistent_spectra() -> None:
    with pytest.raises(ValueError, match="spectra"):
        AcousticProfile(48_000, 512, 128, 0, 1, (0.0,), (0.0,), (1.0,))
