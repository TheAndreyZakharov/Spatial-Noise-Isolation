import numpy as np
import pytest

from spatial_noise_isolation.dsp.voice_activity import VoiceActivityDetector


def test_vad_distinguishes_harmonic_voice_from_shared_white_noise() -> None:
    sample_rate = 48_000
    rng = np.random.default_rng(50)
    detector = VoiceActivityDetector(sample_rate)
    noise = rng.normal(0, 0.05, 4096)
    noise_scores = [
        detector.process(noise[i : i + 256], noise[i : i + 256]) for i in range(0, len(noise), 256)
    ]
    assert max(noise_scores) < 0.5
    detector.reset()
    time = np.arange(4096) / sample_rate
    voice = 0.09 * np.sin(2 * np.pi * 220 * time)
    primary = voice + noise
    reference = 0.25 * voice + noise
    speech_scores = [
        detector.process(primary[i : i + 256], reference[i : i + 256])
        for i in range(0, len(primary), 256)
    ]
    assert max(speech_scores) > 0.5


def test_vad_protects_strong_near_mic_signal() -> None:
    detector = VoiceActivityDetector(48_000)
    block = np.ones(256) * 0.1
    assert detector.process(block, 0.1 * block) > 0.5


def test_vad_rejects_nonfinite_audio_and_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="Invalid VAD settings"):
        VoiceActivityDetector(48_000, relative_threshold_db=float("nan"))
    detector = VoiceActivityDetector(48_000)
    invalid = np.full(256, np.nan)
    with pytest.raises(ValueError, match="finite samples"):
        detector.process(invalid, np.zeros(256))


@pytest.mark.parametrize(("noise_rms", "minimum_protected_share"), [(0.025, 0.3), (0.06, 0.2)])
def test_vad_protects_syllabic_voice_over_equal_level_stationary_noise(
    noise_rms: float, minimum_protected_share: float
) -> None:
    sample_rate = 48_000
    time = np.arange(sample_rate) / sample_rate
    rng = np.random.default_rng(42)
    envelope = np.maximum(0, np.sin(2 * np.pi * 3.2 * time)) ** 1.5
    pitch = 130 + 18 * np.sin(2 * np.pi * 0.7 * time)
    phase = 2 * np.pi * np.cumsum(pitch) / sample_rate
    voice = envelope * (
        0.07 * np.sin(phase)
        + 0.03 * np.sin(2 * phase + 0.2)
        + 0.015 * np.sin(3 * phase + 0.5)
    )
    noise = rng.normal(0, noise_rms, sample_rate)

    speech_detector = VoiceActivityDetector(sample_rate)
    speech_scores = [
        speech_detector.process(
            (voice + noise)[start : start + 256],
            (0.25 * voice + noise)[start : start + 256],
        )
        for start in range(0, sample_rate, 256)
    ]
    noise_detector = VoiceActivityDetector(sample_rate)
    noise_scores = [
        noise_detector.process(noise[start : start + 256], noise[start : start + 256])
        for start in range(0, sample_rate, 256)
    ]
    assert np.mean(np.asarray(speech_scores) >= 0.5) >= minimum_protected_share
    assert np.max(noise_scores) < 0.5
