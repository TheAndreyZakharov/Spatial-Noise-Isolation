import numpy as np

from spatial_noise_isolation import SNIConfig, SNIEngine
from spatial_noise_isolation.calibration import calibrate_voice
from spatial_noise_isolation.dsp.spatial import FullSNIProcessor, ReferenceBlocker
from spatial_noise_isolation.metrics import snr_db


def test_reference_blocker_without_profile_is_delayed_identity() -> None:
    blocker = ReferenceBlocker(512, 128)
    rng = np.random.default_rng(11)
    primary = rng.normal(0, 0.1, 2048)
    reference = rng.normal(0, 0.1, 2048)
    output = np.concatenate(
        [
            blocker.process(primary[i : i + 128], reference[i : i + 128])
            for i in range(0, len(primary), 128)
        ]
    )
    np.testing.assert_allclose(output[384:], reference[:-384], atol=1e-12)


def test_calibrated_blocker_reduces_clean_voice_leakage() -> None:
    sample_rate = 48_000
    time = np.arange(8192) / sample_rate
    primary = 0.1 * np.sin(2 * np.pi * 250 * time)
    reference = 0.3 * primary
    profile = calibrate_voice(primary, reference, sample_rate, 512, 128)
    blocker = ReferenceBlocker(512, 128)
    blocker.set_profile(profile)
    output = np.concatenate(
        [
            blocker.process(primary[i : i + 128], reference[i : i + 128])
            for i in range(0, len(primary), 128)
        ]
    )
    assert np.sqrt(np.mean(output[1024:] ** 2)) < 0.2 * np.sqrt(np.mean(reference[1024:] ** 2))


def test_full_sni_zero_strength_preserves_delayed_primary() -> None:
    config = SNIConfig(mode="nlms", suppression_strength=0, fft_size=512, hop_size=128)
    processor = FullSNIProcessor(config)
    rng = np.random.default_rng(20)
    primary = rng.normal(0, 0.1, 2048)
    reference = rng.normal(0, 0.1, 2048)
    output = np.concatenate(
        [
            processor.process(primary[i : i + 128], reference[i : i + 128], speech_confidence=1)
            for i in range(0, len(primary), 128)
        ]
        + [processor.flush()]
    )
    np.testing.assert_allclose(output[processor.latency_samples :], primary, atol=1e-12)


def test_spatial_engine_exposes_voice_reduced_reference() -> None:
    rng = np.random.default_rng(317)
    voice = rng.normal(0, 0.08, 4096)
    profile = calibrate_voice(voice, 0.3 * voice, 48_000)
    engine = SNIEngine(SNIConfig(mode="spatial-reference", voice_protection=False))
    engine.load_calibration(profile)
    reference = 0.3 * voice[:1024] + rng.normal(0, 0.02, 1024)
    for start in range(0, 1024, 256):
        last_output = engine.process(
            voice[start : start + 256], reference[start : start + 256]
        )
    processed = engine.get_last_processed_reference()
    adaptive = engine.get_last_adaptive_output()
    assert processed.shape == (256,)
    assert adaptive.shape == (256,)
    np.testing.assert_array_equal(adaptive, last_output)
    assert np.all(np.isfinite(processed))
    processed[:] = 0
    assert not np.array_equal(engine.get_last_processed_reference(), processed)
    assert SNIEngine(SNIConfig(mode="bypass")).get_last_processed_reference().size == 0
    assert SNIEngine(SNIConfig(mode="bypass")).get_last_adaptive_output().size == 0


def test_full_sni_improves_known_mixture_after_noise_only_learning() -> None:
    sample_rate = 48_000
    length = 2 * sample_rate
    time = np.arange(length) / sample_rate
    clean = 0.06 * np.sin(2 * np.pi * 220 * time)
    clean += 0.03 * np.sin(2 * np.pi * 440 * time)
    calibration = calibrate_voice(clean, 0.25 * clean, sample_rate)
    clean[: sample_rate // 2] = 0
    noise = np.random.default_rng(31).normal(0, 0.045, length)
    primary = clean + 0.7 * noise
    reference = 0.25 * clean + noise
    engine = SNIEngine(SNIConfig(mode="full-sni"))
    engine.load_calibration(calibration)
    output = np.concatenate(
        [
            engine.process(primary[i : i + 256], reference[i : i + 256])
            for i in range(0, length, 256)
        ]
        + [engine.flush()]
    )[engine.latency_samples : engine.latency_samples + length]
    speech = slice(sample_rate // 2, None)
    assert snr_db(output[speech], clean[speech]) > snr_db(primary[speech], clean[speech]) + 1
