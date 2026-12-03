import json

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.experiments.session import SessionReader, minmax_envelope


def test_session_reader_seeks_bounded_excerpt_and_validates_tracks(tmp_path) -> None:
    rate = 48_000
    source = np.linspace(-0.5, 0.5, rate * 2, dtype=np.float32)
    for name, values in (
        ("primary", source),
        ("reference", 0.5 * source),
        ("processed", source.copy()),
        ("removed", np.zeros_like(source)),
    ):
        sf.write(tmp_path / f"{name}.wav", values, rate, subtype="FLOAT")
    (tmp_path / "metadata.json").write_text(json.dumps({"mode": "bypass"}))
    (tmp_path / "metrics.json").write_text(json.dumps({"recorded_samples": len(source)}))
    reader = SessionReader(tmp_path)
    segment = reader.read_segment(1.5, 1.0)
    assert reader.duration_s == 2.0
    assert segment.start_frame == 72_000
    assert segment.tracks["primary"].size == 24_000
    assert segment.tracks["primary"][0] == source[72_000]
    assert segment.tracks["removed"].size == 24_000
    assert reader.metadata["mode"] == "bypass"
    assert reader.metrics["recorded_samples"] == len(source)
    with pytest.raises(ValueError, match="after the end"):
        reader.read_segment(2.0, 1.0)
    sf.write(tmp_path / "reference.wav", source[:100], rate, subtype="FLOAT")
    with pytest.raises(ValueError, match="different"):
        SessionReader(tmp_path)


def test_minmax_envelope_preserves_short_transient() -> None:
    signal = np.zeros(10_000, dtype=np.float32)
    signal[4444] = 0.9
    signal[4445] = -0.8
    times, values = minmax_envelope(signal, 48_000, 48_000, max_points=400)
    assert len(times) == len(values) <= 400
    assert values.max() == 0.9
    assert values.min() == -0.8
    assert np.all(np.diff(times) >= 0)
