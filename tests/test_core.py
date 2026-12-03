import numpy as np
import pytest

from spatial_noise_isolation import SNIConfig, SNIEngine
from spatial_noise_isolation.calibration import calibrate_voice
from spatial_noise_isolation.dsp.adaptive import AdaptiveResult
from spatial_noise_isolation.dsp.analysis import (
    dbfs,
    gcc_phat,
    normalized_correlation,
    peak_dbfs,
    rms,
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_rate", 48_000.0),
        ("block_size", True),
        ("fft_size", 1024.0),
        ("regularization", float("nan")),
        ("voice_threshold_db", float("inf")),
        ("voice_threshold_db", 60.1),
        ("voice_protection", 1),
        ("hop_size", 1024),
    ],
)
def test_config_rejects_invalid_scalar_types_and_nonfinite_values(field, value) -> None:
    with pytest.raises(ValueError):
        SNIConfig(**{field: value})


def test_bypass_preserves_signal_and_tracks_state() -> None:
    signal = np.linspace(-0.8, 0.8, 257, dtype=np.float32)
    engine = SNIEngine(SNIConfig(mode="bypass"))
    actual = engine.process(signal, np.zeros_like(signal))
    np.testing.assert_array_equal(actual, signal)
    np.testing.assert_array_equal(engine.get_last_aligned_primary(), signal)
    np.testing.assert_array_equal(engine.get_last_removed(), np.zeros_like(signal))
    assert engine.get_state().processed_samples == 257
    assert engine.get_metrics()["processing_ms_p99"] > 0
    assert engine.get_metrics()["real_time_factor"] > 0
    assert engine.flush().size == 0
    assert engine.get_filter_taps().size == 0
    assert engine.get_spectral_gain().size == 0


def test_nlms_reduces_correlated_noise() -> None:
    rng = np.random.default_rng(12)
    reference = rng.normal(0, 0.15, 24_000)
    primary = 0.7 * reference
    engine = SNIEngine(
        SNIConfig(
            filter_length=8, adaptation_rate=0.4, suppression_strength=1, voice_protection=False
        )
    )
    output = np.concatenate(
        [
            engine.process(primary[i : i + 256], reference[i : i + 256])
            for i in range(0, len(primary), 256)
        ]
    )
    assert rms(output[4096:]) < rms(primary[4096:]) * 0.05


def test_manual_subtraction_uses_configured_reference_gain() -> None:
    reference = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    primary = 0.75 * reference
    engine = SNIEngine(
        SNIConfig(
            mode="manual-subtraction",
            reference_gain=0.75,
            suppression_strength=1,
            voice_protection=False,
        )
    )
    output = engine.process(primary, reference)
    np.testing.assert_allclose(output, 0, atol=1e-7)
    np.testing.assert_allclose(engine.get_last_estimated_noise(), primary, atol=1e-7)


def test_strength_changes_without_resetting_adaptive_filter() -> None:
    rng = np.random.default_rng(43)
    reference = rng.normal(0, 0.1, 4096)
    primary = 0.7 * reference
    engine = SNIEngine(SNIConfig(voice_protection=False, suppression_strength=1))
    for i in range(0, 2048, 256):
        engine.process(primary[i : i + 256], reference[i : i + 256])
    previous_norm = engine.get_diagnostics()["filter_norm"]
    engine.set_suppression_strength(0)
    output = engine.process(primary[2048:2304], reference[2048:2304])
    assert engine.get_metrics()["suppression_strength_target"] == 0
    assert engine.get_metrics()["suppression_strength_applied"] == pytest.approx(0.75)
    assert engine.get_diagnostics()["filter_norm"] > 0
    assert previous_norm > 0
    assert np.linalg.norm(engine.get_filter_taps()) > 0
    assert rms(output) > 0
    with pytest.raises(ValueError):
        engine.set_suppression_strength(float("nan"))


def test_reset_and_reconfigure_clear_state_and_rebuild_processing() -> None:
    rng = np.random.default_rng(218)
    reference = rng.normal(0, 0.08, 2048)
    primary = 0.6 * reference
    engine = SNIEngine(SNIConfig(filter_length=16, voice_protection=False))
    for start in range(0, 2048, 256):
        engine.process(primary[start : start + 256], reference[start : start + 256])
    assert np.linalg.norm(engine.get_filter_taps()) > 0
    assert engine.get_state().processed_samples == 2048
    engine.reset()
    assert engine.get_state().processed_samples == 0
    assert engine.get_metrics()["real_time_factor"] == 0
    np.testing.assert_array_equal(engine.get_filter_taps(), np.zeros(16))
    spectral = SNIConfig(
        block_size=128, hop_size=128, fft_size=512, mode="wiener", voice_protection=False
    )
    engine.configure(spectral)
    assert engine.config == spectral
    assert engine.latency_samples == 384
    assert engine.get_state().processed_samples == 0
    assert engine.get_spectral_gain().shape == (257,)
    assert engine.get_diagnostics()["latency_samples"] == 384
    engine.process(np.zeros(128), np.zeros(128))
    assert engine.flush().shape == (384,)
    with pytest.raises(ValueError, match="one STFT hop"):
        engine.process(np.zeros(64), np.zeros(64))


def test_exported_calibration_is_invalidated_by_reconfiguration() -> None:
    rng = np.random.default_rng(219)
    voice = rng.normal(0, 0.08, 4096)
    profile = calibrate_voice(voice, 0.25 * voice, 48_000)
    engine = SNIEngine(SNIConfig(mode="full-sni"))
    with pytest.raises(ValueError, match="No calibration"):
        engine.export_calibration()
    engine.load_calibration(profile)
    assert engine.export_calibration() == profile
    assert engine.get_diagnostics()["calibrated"] == "True"
    assert engine.get_filter_taps().size == engine.config.filter_length
    assert engine.get_spectral_gain().size == engine.config.fft_size // 2 + 1
    engine.configure(SNIConfig(mode="bypass"))
    with pytest.raises(ValueError, match="No calibration"):
        engine.export_calibration()


def test_nonfinite_filter_output_is_rejected_before_state_advances(monkeypatch) -> None:
    engine = SNIEngine(SNIConfig(voice_protection=False))

    def broken_filter(*_args, **_kwargs):
        return AdaptiveResult(np.array([np.nan]), np.array([0.0]))

    monkeypatch.setattr(engine._filter, "process", broken_filter)
    with pytest.raises(FloatingPointError, match="non-finite"):
        engine.process(np.array([0.1]), np.array([0.1]))
    assert engine.get_state().processed_samples == 0


def test_blocks_preserve_filter_state() -> None:
    rng = np.random.default_rng(6)
    reference = rng.normal(0, 0.1, 1024)
    primary = reference.copy()
    config = SNIConfig(filter_length=8, voice_protection=False)
    whole = SNIEngine(config).process(primary, reference)
    split_engine = SNIEngine(config)
    split = np.concatenate(
        [
            split_engine.process(primary[:300], reference[:300]),
            split_engine.process(primary[300:], reference[300:]),
        ]
    )
    np.testing.assert_allclose(split, whole, atol=1e-7)


def test_rejects_nonfinite_and_mismatched_blocks() -> None:
    engine = SNIEngine()
    with pytest.raises(ValueError):
        engine.process(np.array([np.nan]), np.array([0.0]))
    with pytest.raises(ValueError):
        engine.process(np.ones(2), np.ones(3))


def test_analysis_known_delay_and_silence() -> None:
    rng = np.random.default_rng(4)
    primary = rng.normal(size=2048)
    reference = np.concatenate((np.zeros(11), primary[:-11]))
    lag, confidence, _ = gcc_phat(primary, reference, 48_000)
    assert lag == pytest.approx(11, abs=0.1)
    assert confidence > 2
    assert gcc_phat(np.zeros(32), np.zeros(32), 48_000)[:2] == (0, 0)


def test_gcc_phat_interpolates_half_sample_peak() -> None:
    rng = np.random.default_rng(63)
    primary = rng.normal(size=4096)
    reference = np.interp(
        np.arange(primary.size) - 3.5,
        np.arange(primary.size),
        primary,
        left=0,
        right=0,
    )
    lag, confidence, _ = gcc_phat(primary, reference, 48_000)
    assert lag == pytest.approx(3.5, abs=0.15)
    assert confidence > 2


def test_levels_and_correlation() -> None:
    assert rms([]) == 0
    assert dbfs([0, 0]) == float("-inf")
    assert peak_dbfs([0, 0]) == float("-inf")
    assert peak_dbfs([0.5, -1]) == 0
    lags, corr = normalized_correlation([1, -1, 1], [1, -1, 1])
    assert lags[np.argmax(corr)] == 0
    assert corr.max() == pytest.approx(1)


def test_spectral_engine_preserves_clean_voice_with_known_latency() -> None:
    rng = np.random.default_rng(19)
    primary = rng.normal(0, 0.1, 2048)
    reference = np.zeros_like(primary)
    engine = SNIEngine(SNIConfig(mode="wiener"))
    output = np.concatenate(
        [
            engine.process(primary[i : i + 256], reference[i : i + 256])
            for i in range(0, len(primary), 256)
        ]
        + [engine.flush()]
    )
    assert engine.latency_samples == 768
    assert engine.get_spectral_gain().shape == (513,)
    np.testing.assert_allclose(output[768:], primary, atol=1e-7)


def test_spectral_gain_reports_effective_mask() -> None:
    engine = SNIEngine(SNIConfig(mode="wiener", suppression_strength=0, voice_protection=False))
    engine.process(np.ones(256) * 0.1, np.zeros(256))
    np.testing.assert_array_equal(engine.get_spectral_gain(), np.ones(513))


@pytest.mark.parametrize("mode", ["nlms", "fdaf", "wiener", "spatial-reference", "full-sni"])
def test_checkpoint_continues_exact_processing(mode) -> None:
    rng = np.random.default_rng(801)
    primary = rng.normal(0, 0.07, 12 * 256)
    reference = 0.4 * primary + rng.normal(0, 0.03, primary.size)
    config = SNIConfig(mode=mode, voice_protection=False)
    profile = calibrate_voice(primary, reference, 48_000)
    original = SNIEngine(config)
    restored = SNIEngine(config)
    if mode in ("spatial-reference", "full-sni"):
        original.load_calibration(profile)
        restored.load_calibration(profile)
    for start in range(0, 6 * 256, 256):
        original.process(primary[start : start + 256], reference[start : start + 256])
    state = original.export_checkpoint()
    restored.import_checkpoint(state)
    for start in range(6 * 256, primary.size, 256):
        left = primary[start : start + 256]
        right = reference[start : start + 256]
        np.testing.assert_array_equal(original.process(left, right), restored.process(left, right))
        np.testing.assert_array_equal(
            original.get_last_aligned_primary(), restored.get_last_aligned_primary()
        )
    assert restored.get_state().processed_samples == len(primary)


def test_checkpoint_rejects_wrong_configuration_and_corrupt_arrays() -> None:
    engine = SNIEngine(SNIConfig(mode="wiener"))
    checkpoint = engine.export_checkpoint()
    with pytest.raises(ValueError, match="configuration"):
        SNIEngine(SNIConfig(mode="nlms")).import_checkpoint(checkpoint)
    bad = dict(checkpoint)
    bad["stft_analysis"] = np.full(1024, np.nan)
    with pytest.raises(ValueError, match="Non-finite"):
        engine.import_checkpoint(bad)


def test_removed_signal_uses_algorithmic_delay() -> None:
    rng = np.random.default_rng(29)
    primary = rng.normal(0, 0.1, 4096).astype(np.float32)
    reference = np.zeros_like(primary)
    engine = SNIEngine(SNIConfig(mode="wiener"))
    removed = []
    aligned = []
    for i in range(0, len(primary), 256):
        output = engine.process(primary[i : i + 256], reference[i : i + 256])
        delayed = engine.get_last_aligned_primary()
        aligned.append(delayed)
        removed.append(engine.get_last_removed())
        np.testing.assert_allclose(removed[-1], delayed - output, atol=1e-7)
    np.testing.assert_array_equal(np.concatenate(aligned)[:768], np.zeros(768))
    np.testing.assert_allclose(np.concatenate(removed)[768:], 0, atol=1e-7)


def test_full_sni_requires_profile_and_tracks_double_latency() -> None:
    rng = np.random.default_rng(21)
    voice = rng.normal(0, 0.1, 4096)
    profile = calibrate_voice(voice, 0.2 * voice, 48_000)
    engine = SNIEngine(SNIConfig(mode="full-sni", suppression_strength=0))
    with pytest.raises(ValueError, match="calibration"):
        engine.process(voice[:256], voice[:256])
    engine.load_calibration(profile)
    output = np.concatenate(
        [
            engine.process(voice[i : i + 256], 0.2 * voice[i : i + 256])
            for i in range(0, len(voice), 256)
        ]
        + [engine.flush()]
    )
    assert engine.latency_samples == 1536
    np.testing.assert_allclose(output[1536:], voice, atol=1e-7)


def test_spatial_reference_has_one_stft_latency() -> None:
    rng = np.random.default_rng(31)
    voice = rng.normal(0, 0.1, 4096)
    profile = calibrate_voice(voice, 0.2 * voice, 48_000)
    engine = SNIEngine(SNIConfig(mode="spatial-reference", suppression_strength=0))
    with pytest.raises(ValueError, match="calibration"):
        engine.process(voice[:256], voice[:256])
    engine.load_calibration(profile)
    output = np.concatenate(
        [
            engine.process(voice[i : i + 256], 0.2 * voice[i : i + 256])
            for i in range(0, len(voice), 256)
        ]
        + [engine.flush()]
    )
    assert engine.latency_samples == 768
    np.testing.assert_allclose(output[768:], voice, atol=1e-7)


def test_full_noise_estimate_is_aligned_with_final_output() -> None:
    rng = np.random.default_rng(35)
    voice = rng.normal(0, 0.1, 4096)
    profile = calibrate_voice(voice, 0.2 * voice, 48_000)
    reference = rng.normal(0, 0.1, 4096)
    primary = 0.6 * reference
    spatial = SNIEngine(SNIConfig(mode="spatial-reference", voice_protection=False))
    full = SNIEngine(SNIConfig(mode="full-sni", voice_protection=False))
    for engine in (spatial, full):
        engine.load_calibration(profile)
    estimates = []
    delayed_estimates = []
    for i in range(0, len(reference), 256):
        spatial.process(primary[i : i + 256], reference[i : i + 256])
        full.process(primary[i : i + 256], reference[i : i + 256])
        estimates.append(spatial.get_last_estimated_noise())
        delayed_estimates.append(full.get_last_estimated_noise())
    actual = np.concatenate(delayed_estimates)
    expected = np.pad(np.concatenate(estimates)[:-768], (768, 0))
    np.testing.assert_allclose(actual, expected, atol=1e-7)
