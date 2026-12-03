import numpy as np
import pytest

from spatial_noise_isolation.dsp.analysis import gcc_phat
from spatial_noise_isolation.synchronization import StreamingPairAligner


@pytest.mark.parametrize("lag", [-4.5, 4.5])
def test_streaming_alignment_removes_known_fractional_lag(lag: float) -> None:
    rng = np.random.default_rng(982)
    source = np.convolve(rng.normal(size=4096), np.ones(9) / 9, mode="same")
    samples = np.arange(source.size)
    if lag > 0:
        primary = source
        reference = np.interp(samples - lag, samples, source, left=0, right=0)
    else:
        primary = np.interp(samples + lag, samples, source, left=0, right=0)
        reference = source
    aligner = StreamingPairAligner(lag, 48_000)
    aligned = [
        aligner.process(primary[start : start + 256], reference[start : start + 256])
        for start in range(0, source.size, 256)
    ]
    left = np.concatenate([pair[0] for pair in aligned])
    right = np.concatenate([pair[1] for pair in aligned])
    estimated, confidence, _ = gcc_phat(left[512:], right[512:], 48_000)
    assert abs(estimated) < 0.2
    assert confidence > 2


def test_streaming_alignment_checkpoint_preserves_delay_history() -> None:
    rng = np.random.default_rng(983)
    primary = rng.normal(size=1024)
    reference = rng.normal(size=1024)
    first = StreamingPairAligner(12.25, 48_000)
    first.process(primary[:512], reference[:512])
    second = StreamingPairAligner(12.25, 48_000)
    second.import_checkpoint(first.export_checkpoint())
    actual = first.process(primary[512:], reference[512:])
    restored = second.process(primary[512:], reference[512:])
    np.testing.assert_array_equal(actual[0], restored[0])
    np.testing.assert_array_equal(actual[1], restored[1])
    with pytest.raises(ValueError, match="lag"):
        StreamingPairAligner(0, 48_000).import_checkpoint(first.export_checkpoint())


def test_lag_change_and_mid_transition_checkpoint_are_deterministic() -> None:
    rng = np.random.default_rng(984)
    primary = rng.normal(0, 0.1, 4096)
    reference = rng.normal(0, 0.1, 4096)
    original = StreamingPairAligner(0, 48_000)
    original.process(primary[:512], reference[:512])
    original.set_lag(8.5, transition_samples=1024)
    original.process(primary[512:768], reference[512:768])
    original.set_lag(-5.25, transition_samples=1024)
    restored = StreamingPairAligner(-5.25, 48_000)
    restored.import_checkpoint(original.export_checkpoint())
    for start in range(768, primary.size, 256):
        left = primary[start : start + 256]
        right = reference[start : start + 256]
        actual = original.process(left, right)
        replayed = restored.process(left, right)
        np.testing.assert_array_equal(actual[0], replayed[0])
        np.testing.assert_array_equal(actual[1], replayed[1])
    assert original.reference_lag_samples == -5.25
    assert original.primary.delay == 0
    assert original.reference.delay == 5.25


def test_alignment_checkpoint_rejects_corrupt_reference_atomically() -> None:
    aligner = StreamingPairAligner(3, 48_000)
    signal = np.arange(256, dtype=np.float64)
    aligner.process(signal, signal)
    before = aligner.export_checkpoint()
    corrupt = dict(before)
    corrupt["sync_reference_history"] = np.full_like(before["sync_reference_history"], np.nan)
    with pytest.raises(ValueError, match="Non-finite"):
        aligner.import_checkpoint(corrupt)
    after = aligner.export_checkpoint()
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])


def test_alignment_imports_legacy_constant_delay_checkpoint() -> None:
    aligner = StreamingPairAligner(3, 48_000)
    old = {
        "sync_reference_lag": np.asarray(3.0, dtype=np.float64),
        "sync_primary_history": np.arange(7, dtype=np.float64),
        "sync_reference_history": np.arange(4, dtype=np.float64),
    }
    aligner.import_checkpoint(old)
    np.testing.assert_array_equal(aligner.primary.history[:7], old["sync_primary_history"])
