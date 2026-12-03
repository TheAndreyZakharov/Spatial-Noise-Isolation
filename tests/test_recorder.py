import json
import threading

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.audio.live import Frame
from spatial_noise_isolation.audio.recorder import SessionRecorder
from spatial_noise_isolation.experiments.session import SessionReader


def test_session_recorder_writes_aligned_tracks_and_metadata(tmp_path) -> None:
    session = tmp_path / "session"
    recorder = SessionRecorder(session, 48_000, {"mode": "bypass"})
    source = np.linspace(-0.1, 0.1, 256, dtype=np.float32)
    frame = Frame(
        source,
        0.5 * source,
        source.copy(),
        source.copy(),
        np.zeros_like(source),
        np.zeros_like(source),
        -20.0,
        -26.0,
        -20.0,
    )
    for _ in range(3):
        recorder.submit(frame)
    recorder.stop()
    for name, expected in (
        ("primary", source),
        ("reference", 0.5 * source),
        ("aligned_primary", source),
        ("estimated_noise", np.zeros_like(source)),
        ("processed", source),
        ("removed", np.zeros_like(source)),
    ):
        actual, rate = sf.read(session / f"{name}.wav", dtype="float32")
        assert rate == 48_000
        np.testing.assert_array_equal(actual, np.tile(expected, 3))
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["frames_written"] == 768
    assert metadata["recorded_duration_s"] == 768 / 48_000
    assert metadata["first_input_adc_time_s"] is None
    assert metadata["dropped_blocks"] == 0
    assert metadata["mode"] == "bypass"
    metrics = json.loads((session / "metrics.json").read_text())
    assert metrics["recorded_samples"] == 768
    assert metrics["tracks"]["primary"]["peak_dbfs"] == pytest.approx(-20, abs=1e-5)
    assert metrics["tracks"]["primary"]["clipped_samples"] == 0
    assert metrics["tracks"]["removed"]["rms_dbfs"] is None


def test_spatial_session_records_processed_reference_track(tmp_path) -> None:
    session = tmp_path / "spatial"
    recorder = SessionRecorder(session, 48_000, {"mode": "spatial-reference"})
    primary = np.linspace(-0.1, 0.1, 256, dtype=np.float32)
    processed_reference = 0.25 * primary
    frame = Frame(
        primary,
        primary,
        primary,
        primary,
        np.zeros_like(primary),
        np.zeros_like(primary),
        -20,
        -20,
        -20,
        processed_reference=processed_reference,
    )
    recorder.submit(frame)
    recorder.stop()
    saved, rate = sf.read(session / "processed_reference.wav", dtype="float32")
    assert rate == 48_000
    np.testing.assert_array_equal(saved, processed_reference)
    segment = SessionReader(session).read_segment(0, 0.01)
    np.testing.assert_array_equal(segment.tracks["processed_reference"], processed_reference)
    metrics = json.loads((session / "metrics.json").read_text())
    assert metrics["tracks"]["processed_reference"]["clipped_samples"] == 0


def test_recorder_finalizes_other_tracks_when_a_track_close_fails(tmp_path) -> None:
    recorder = SessionRecorder(tmp_path / "close-error", 48_000, {"mode": "bypass"})
    target = next(iter(recorder._files.values()))

    class CloseProxy:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def close(self) -> None:
            self.wrapped.close()
            raise OSError("simulated close failure")

    target_name = next(name for name, file in recorder._files.items() if file is target)
    recorder._files[target_name] = CloseProxy(target)
    recorder.stop()
    recorder.stop()
    metadata = json.loads((recorder.directory / "metadata.json").read_text())
    assert metadata["error"] == "Could not close audio track: simulated close failure"
    assert (recorder.directory / "metrics.json").exists()


def test_recorder_concurrent_stop_finalizes_once(tmp_path) -> None:
    recorder = SessionRecorder(tmp_path / "concurrent-stop", 48_000, {"mode": "bypass"})
    threads = [threading.Thread(target=recorder.stop) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    metadata = json.loads((recorder.directory / "metadata.json").read_text())
    assert metadata["ended_utc"]
    assert metadata["error"] is None
