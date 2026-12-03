import json
import queue
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation import SNIConfig, SNIEngine, cli
from spatial_noise_isolation.audio import live
from spatial_noise_isolation.audio.output import OutputSink
from spatial_noise_isolation.calibration import calibrate_voice


class FakeInputStream:
    def __init__(self, *, callback, **_kwargs):
        self.callback = callback
        self.active = True

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        pass


def test_live_worker_rejects_invalid_channel_mapping() -> None:
    with pytest.raises(ValueError, match="different"):
        live.AudioWorker(0, 1, 1, SNIConfig())
    with pytest.raises(ValueError, match="nonnegative"):
        live.AudioWorker(0, -1, 1, SNIConfig())
    with pytest.raises(ValueError, match="External audio routing is disabled"):
        live.AudioWorker(0, 0, 1, SNIConfig(), output_devices=(2,))


def test_pairing_failure_is_reported_instead_of_silently_killing_worker(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)

    def fail_pairing(self, pairer):
        raise ValueError("bad input data")

    monkeypatch.setattr(live.AudioWorker, "_next_independent_pair", fail_pairing)
    worker = live.AudioWorker(3, 0, 0, SNIConfig(mode="bypass"), reference_device=7)
    worker.start()
    try:
        worker.thread.join(timeout=2)
        assert not worker.thread.is_alive()
        assert worker.stop_event.is_set()
        assert "bad input data" in worker.error
    finally:
        worker.stop()


def test_live_worker_uses_active_mono_channel_and_skips_empty_umc22_input(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    worker = live.AudioWorker(0, 0, 2, SNIConfig(mode="bypass"))
    worker.start()
    primary = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    reference = np.linspace(0.1, -0.1, 256, dtype=np.float32)
    incoming = np.column_stack((primary, np.zeros_like(primary), reference))
    assert worker.stream is not None
    worker.stream.callback(incoming, 256, None, None)
    frame = worker.frames.get(timeout=2)
    np.testing.assert_array_equal(frame.primary, primary)
    np.testing.assert_array_equal(frame.reference, reference)
    np.testing.assert_array_equal(frame.output, primary)
    worker.stop()


def test_live_worker_captures_and_pairs_two_independent_devices(monkeypatch) -> None:
    streams = {}

    class DeviceInputStream(FakeInputStream):
        def __init__(self, *, callback, device, **_kwargs):
            super().__init__(callback=callback)
            self.device = device
            streams[device] = self

    monkeypatch.setattr(live.sd, "InputStream", DeviceInputStream)
    worker = live.AudioWorker(
        3,
        0,
        0,
        SNIConfig(mode="bypass"),
        reference_device=7,
    )
    worker.start()
    assert set(streams) == {3, 7}
    sample_rate = 48_000
    reference_rate = 48_006
    block_size = 256
    for block in range(12):
        start = block * block_size
        p_times = 3 + start / sample_rate + np.arange(block_size) / sample_rate
        r_times = 3 + start / reference_rate + np.arange(block_size) / reference_rate
        primary = np.sin(2 * np.pi * 500 * p_times).astype(np.float32)
        reference = np.sin(2 * np.pi * 500 * r_times).astype(np.float32)
        streams[7].callback(
            reference[:, None],
            block_size,
            SimpleNamespace(
                inputBufferAdcTime=103.0002 + start / reference_rate,
                currentTime=103.0052 + start / reference_rate,
            ),
            None,
        )
        streams[3].callback(
            primary[:, None],
            block_size,
            SimpleNamespace(
                inputBufferAdcTime=3 + start / sample_rate,
                currentTime=3.005 + start / sample_rate,
            ),
            None,
        )
        time.sleep(block_size / sample_rate)
    frame = worker.frames.get(timeout=2)
    assert frame.primary.shape == (block_size,)
    assert frame.reference.shape == (block_size,)
    assert np.corrcoef(frame.primary, frame.reference)[0, 1] > 0.99
    worker.stop()
    assert streams[3].active is False
    assert streams[7].active is False


def test_live_worker_captures_processes_routes_and_records(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(OutputSink, "start", lambda self: None)
    monkeypatch.setattr(OutputSink, "stop", lambda self: None)
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"), monitor_device=2)
    worker.start()
    recording = tmp_path / "recording"
    worker.start_recording(recording)
    primary = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    reference = np.zeros(256, dtype=np.float32)
    incoming = np.column_stack((primary, reference))
    assert worker.stream is not None
    worker.stream.callback(
        incoming,
        256,
        SimpleNamespace(inputBufferAdcTime=12.5, currentTime=12.6),
        None,
    )
    frame = worker.frames.get(timeout=2)
    assert frame.input_adc_time == 12.5
    assert frame.callback_time == 12.6
    assert frame.primary_peak_dbfs == pytest.approx(20 * np.log10(0.2))
    np.testing.assert_array_equal(frame.primary, primary)
    np.testing.assert_array_equal(frame.output, primary)
    np.testing.assert_array_equal(frame.aligned_primary, primary)
    np.testing.assert_array_equal(frame.removed, np.zeros_like(primary))
    stereo = np.zeros((256, 2), dtype=np.float32)
    assert worker.monitor_output is not None
    worker.monitor_output.render(stereo)
    np.testing.assert_array_equal(stereo[:, 0], primary)
    np.testing.assert_array_equal(stereo[:, 1], primary)
    worker.stop()
    assert (recording / "primary.wav").exists()
    assert (recording / "metadata.json").exists()
    assert (recording / "configuration.json").exists()
    assert (recording / "timestamps.csv").read_text().splitlines() == [
        "recorded_sample_index,input_adc_time_s,callback_time_s",
        "0,12.5,12.6",
    ]
    assert json.loads((recording / "metadata.json").read_text())["first_input_adc_time_s"] == 12.5


def test_live_worker_routes_headphone_source_separately(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(OutputSink, "start", lambda self: None)
    monkeypatch.setattr(OutputSink, "stop", lambda self: None)
    worker = live.AudioWorker(
        0,
        0,
        1,
        SNIConfig(mode="bypass"),
        monitor_device=3,
        monitor_source="removed",
    )
    worker.start()
    incoming = np.column_stack((np.ones(256), np.zeros(256))).astype(np.float32)
    assert worker.stream is not None
    worker.stream.callback(incoming, 256, None, None)
    worker.frames.get(timeout=2)
    assert worker.monitor_output is not None
    stereo = np.empty((256, 2), dtype=np.float32)
    worker.monitor_output.render(stereo)
    np.testing.assert_array_equal(stereo, 0)
    assert worker.outputs == []
    worker.stop()


def test_recorded_control_event_is_relative_to_session_start(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="manual-subtraction", voice_protection=False))
    worker.start()
    incoming = np.column_stack((np.ones(256), np.zeros(256))).astype(np.float32)
    assert worker.stream is not None
    worker.stream.callback(incoming, 256, None, None)
    worker.frames.get(timeout=2)
    session = tmp_path / "session"
    worker.start_recording(session)
    worker.set_suppression_strength(0.25)
    worker.stream.callback(incoming, 256, None, None)
    worker.frames.get(timeout=2)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["capture_sample_index_at_start"] == 256
    assert metadata["checkpoint_file"] == "state.npz"
    assert metadata["parameter_events"] == [{"sample_index": 0, "suppression_strength": 0.25}]


def test_recording_checkpoint_replays_learned_filter_state(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    worker = live.AudioWorker(
        0, 0, 1, SNIConfig(mode="nlms", voice_protection=False, filter_length=16)
    )
    worker.start()
    assert worker.stream is not None
    rng = np.random.default_rng(750)
    reference = rng.normal(0, 0.08, 12 * 256).astype(np.float32)
    primary = (0.6 * reference + rng.normal(0, 0.01, reference.size)).astype(np.float32)
    for index in range(8):
        start = index * 256
        pair = np.column_stack((primary[start : start + 256], reference[start : start + 256]))
        worker.stream.callback(pair, 256, None, None)
        worker.frames.get(timeout=2)
    session = tmp_path / "trained-session"
    worker.start_recording(session)
    for index in range(8, 12):
        start = index * 256
        pair = np.column_stack((primary[start : start + 256], reference[start : start + 256]))
        worker.stream.callback(pair, 256, None, None)
        worker.frames.get(timeout=2)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["capture_sample_index_at_start"] == 8 * 256
    assert (session / "state.npz").exists()
    replayed = tmp_path / "replayed.wav"
    cli._replay(
        SimpleNamespace(session=session, mode=None, strength=None, profile=None, output=replayed)
    )
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7
    actual, _ = sf.read(replayed, dtype="float32")
    recorded, _ = sf.read(session / "processed.wav", dtype="float32")
    np.testing.assert_array_equal(actual, recorded)


def test_manual_input_lag_records_and_replays(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    config = SNIConfig(
        mode="manual-subtraction", suppression_strength=1, voice_protection=False
    )
    worker = live.AudioWorker(0, 0, 1, config, input_lag_samples=3)
    worker.start()
    assert worker.stream is not None
    rng = np.random.default_rng(961)
    primary = rng.normal(0, 0.1, 1024).astype(np.float32)
    reference = np.pad(primary[:-3], (3, 0))
    for index in range(2):
        start = index * 256
        worker.stream.callback(
            np.column_stack((primary[start : start + 256], reference[start : start + 256])),
            256, None, None,
        )
        worker.frames.get(timeout=2)
    session = tmp_path / "aligned-session"
    worker.start_recording(session)
    for index in range(2, 4):
        start = index * 256
        worker.stream.callback(
            np.column_stack((primary[start : start + 256], reference[start : start + 256])),
            256, None, None,
        )
        frame = worker.frames.get(timeout=2)
        np.testing.assert_allclose(frame.output, 0, atol=1e-7)
    worker.stop()
    synchronized, _ = sf.read(session / "synchronized_primary.wav", dtype="float32")
    np.testing.assert_array_equal(synchronized, primary[512 - 3 : 1024 - 3])
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["input_lag_samples"] == 3
    assert metadata["capture_sample_index_at_start"] == 512
    replayed = tmp_path / "lag-replayed.wav"
    cli._replay(
        SimpleNamespace(session=session, mode=None, strength=None, profile=None, output=replayed)
    )
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7


def test_live_lag_change_is_recorded_and_replayed(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    config = SNIConfig(mode="manual-subtraction", suppression_strength=1, voice_protection=False)
    worker = live.AudioWorker(0, 0, 1, config)
    worker.start()
    assert worker.stream is not None
    session = tmp_path / "changing-lag"
    worker.start_recording(session)
    rng = np.random.default_rng(962)
    primary = rng.normal(0, 0.1, 8 * 256).astype(np.float32)
    reference = np.pad(primary[:-3], (3, 0))
    for index in range(8):
        if index == 2:
            worker.set_input_lag_samples(3)
        start = index * 256
        worker.stream.callback(
            np.column_stack((primary[start : start + 256], reference[start : start + 256])),
            256, None, None,
        )
        frame = worker.frames.get(timeout=2)
        if index == 7:
            np.testing.assert_allclose(frame.output, 0, atol=1e-7)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["input_lag_samples"] == 0
    assert metadata["input_lag_events"] == [
        {"sample_index": 512, "input_lag_samples": 3.0}
    ]
    replayed = tmp_path / "changing-lag-replayed.wav"
    cli._replay(
        SimpleNamespace(session=session, mode=None, strength=None, profile=None, output=replayed)
    )
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7


def test_live_mode_changes_are_recorded_and_replayed(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    config = SNIConfig(mode="bypass", suppression_strength=1, voice_protection=False)
    worker = live.AudioWorker(0, 0, 1, config)
    worker.start()
    assert worker.stream is not None
    session = tmp_path / "changing-mode"
    worker.start_recording(session)
    pair = np.full((256, 2), 0.2, dtype=np.float32)
    outputs = []
    for index in range(10):
        if index == 2:
            worker.set_mode("manual-subtraction")
        if index == 3:
            worker.set_mode("bypass")
        worker.stream.callback(pair, 256, None, None)
        outputs.append(worker.frames.get(timeout=2).output)
    worker.stop()
    assert [float(block[0]) for block in outputs] == pytest.approx(
        [0.2, 0.2, 0.15, 0.1, 0.05, 0, 0.05, 0.1, 0.15, 0.2], abs=1e-7
    )
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["mode_events"] == [
        {"sample_index": 512, "mode": "manual-subtraction", "latency_samples": 0},
        {"sample_index": 1536, "mode": "bypass", "latency_samples": 0},
    ]
    assert (session / "processed_reference.wav").is_file()
    assert (session / "adaptive_output.wav").is_file()
    replayed = tmp_path / "mode-replayed.wav"
    cli._replay(SimpleNamespace(
        session=session, mode=None, strength=None, profile=None, output=replayed
    ))
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7
    actual, _ = sf.read(replayed, dtype="float32")
    np.testing.assert_array_equal(actual, np.concatenate(outputs))


def test_spatial_mode_change_records_stages_and_replays(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    rng = np.random.default_rng(968)
    voice = rng.normal(0, 0.08, 4096).astype(np.float32)
    profile = calibrate_voice(voice, 0.25 * voice, 48_000)
    config = SNIConfig(mode="bypass", voice_protection=False)
    worker = live.AudioWorker(0, 0, 1, config, profile=profile)
    worker.start()
    session = tmp_path / "spatial-switch"
    worker.start_recording(session)
    assert worker.stream is not None
    primary = rng.normal(0, 0.05, 8 * 256).astype(np.float32)
    reference = rng.normal(0, 0.05, 8 * 256).astype(np.float32)
    for index in range(8):
        if index == 2:
            worker.set_mode("spatial-reference")
        start = index * 256
        worker.stream.callback(np.column_stack((
            primary[start : start + 256], reference[start : start + 256]
        )), 256, None, None)
        worker.frames.get(timeout=2)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["mode_events"] == [
        {"sample_index": 512, "mode": "spatial-reference", "latency_samples": 768}
    ]
    processed_reference, _ = sf.read(
        session / "processed_reference.wav", dtype="float32"
    )
    assert np.any(processed_reference[512:] != 0)
    replayed = tmp_path / "spatial-replayed.wav"
    cli._replay(SimpleNamespace(
        session=session, mode=None, strength=None, profile=None, output=replayed
    ))
    report = json.loads(capsys.readouterr().out)
    assert report["max_abs_difference"] < 1e-7


def test_recording_after_mode_change_restores_new_engine_checkpoint(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    config = SNIConfig(mode="bypass", voice_protection=False, suppression_strength=1)
    worker = live.AudioWorker(0, 0, 1, config)
    worker.start()
    assert worker.stream is not None
    pair = np.full((256, 2), 0.2, dtype=np.float32)
    worker.stream.callback(pair, 256, None, None)
    worker.frames.get(timeout=2)
    worker.set_mode("manual-subtraction")
    with pytest.raises(RuntimeError, match="mode change"):
        worker.start_recording(tmp_path / "too-early")
    for _ in range(4):
        worker.stream.callback(pair, 256, None, None)
        worker.frames.get(timeout=2)
    session = tmp_path / "after-switch"
    worker.start_recording(session)
    for _ in range(2):
        worker.stream.callback(pair, 256, None, None)
        worker.frames.get(timeout=2)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["capture_sample_index_at_start"] == 5 * 256
    assert metadata["dsp_sample_index_at_start"] == 4 * 256
    assert json.loads((session / "configuration.json").read_text())["mode"] == (
        "manual-subtraction"
    )
    replayed = tmp_path / "after-switch-replayed.wav"
    cli._replay(SimpleNamespace(
        session=session, mode=None, strength=None, profile=None, output=replayed
    ))
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7


def test_mode_and_strength_events_at_same_block_replay_exactly(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    worker = live.AudioWorker(
        0, 0, 1,
        SNIConfig(mode="bypass", suppression_strength=1, voice_protection=False),
    )
    worker.start()
    session = tmp_path / "combined-events"
    worker.start_recording(session)
    assert worker.stream is not None
    pair = np.full((256, 2), 0.2, dtype=np.float32)
    for index in range(6):
        if index == 1:
            worker.set_mode("manual-subtraction")
            worker.set_suppression_strength(0.25)
        worker.stream.callback(pair, 256, None, None)
        worker.frames.get(timeout=2)
    worker.stop()
    metadata = json.loads((session / "metadata.json").read_text())
    assert metadata["mode_events"][0]["sample_index"] == 256
    assert metadata["parameter_events"][0]["sample_index"] == 256
    replayed = tmp_path / "combined-events-replayed.wav"
    cli._replay(SimpleNamespace(
        session=session, mode=None, strength=None, profile=None, output=replayed
    ))
    report = json.loads(capsys.readouterr().out)
    assert report["max_abs_difference"] < 1e-7


def test_nonspatial_capture_accepts_unused_incompatible_profile(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    rng = np.random.default_rng(969)
    voice = rng.normal(0, 0.08, 4096).astype(np.float32)
    profile = calibrate_voice(voice, 0.25 * voice, 44_100)
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"), profile=profile)
    worker.start()
    with pytest.raises(ValueError, match="sample rate"):
        worker.set_mode("spatial-reference")
    worker.stop()


def test_worker_reports_inactive_input_stream(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"))
    worker.start()
    assert worker.stream is not None
    worker.stream.active = False
    assert worker.thread is not None
    worker.thread.join(timeout=2)
    assert worker.error == "Input audio stream became inactive"
    worker.stop()


def test_worker_reports_unexpected_dsp_failure(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)

    class BrokenEngine(SNIEngine):
        def process(self, _primary, _reference):
            raise RuntimeError("simulated DSP failure")

    monkeypatch.setattr(live, "SNIEngine", BrokenEngine)
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"))
    worker.start()
    assert worker.stream is not None
    worker.stream.callback(np.zeros((256, 2), dtype=np.float32), 256, None, None)
    assert worker.thread is not None
    worker.thread.join(timeout=2)
    assert worker.error == "RuntimeError: simulated DSP failure"
    worker.stop()


def test_worker_keeps_running_when_gui_drains_full_frame_queue(monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)

    class RacingQueue:
        def __init__(self) -> None:
            self.put_count = 0
            self.frame = None

        def put_nowait(self, frame) -> None:
            self.put_count += 1
            if self.put_count == 1:
                raise queue.Full
            self.frame = frame

        def get_nowait(self):
            raise queue.Empty

    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"))
    frames = RacingQueue()
    worker.frames = frames  # type: ignore[assignment]
    worker.start()
    assert worker.stream is not None
    worker.stream.callback(np.zeros((256, 2), dtype=np.float32), 256, None, None)
    import time

    deadline = time.monotonic() + 2
    while frames.frame is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert frames.frame is not None
    assert worker.error is None
    worker.stop()


def test_worker_preserves_recording_error_after_stop(tmp_path) -> None:
    worker = live.AudioWorker(0, 0, 1, SNIConfig(mode="bypass"))
    directory = tmp_path / "recording"
    worker.start_recording(directory)
    assert worker.recorder is not None
    worker.recorder.error = "simulated disk failure"
    assert worker.stop_recording() == directory
    assert worker.recording_error == "simulated disk failure"
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["error"] == "simulated disk failure"


def test_spatial_live_worker_records_voice_reduced_reference(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    rng = np.random.default_rng(318)
    voice = rng.normal(0, 0.08, 4096).astype(np.float32)
    profile = calibrate_voice(voice, 0.25 * voice, 48_000)
    worker = live.AudioWorker(
        0,
        0,
        1,
        SNIConfig(mode="spatial-reference", voice_protection=False),
        profile=profile,
    )
    worker.start()
    directory = tmp_path / "spatial-session"
    worker.start_recording(directory)
    assert worker.stream is not None
    for start in range(0, 1024, 256):
        pair = np.column_stack((voice[start : start + 256], 0.25 * voice[start : start + 256]))
        worker.stream.callback(pair, 256, None, None)
        frame = worker.frames.get(timeout=2)
        assert frame.processed_reference.shape == (256,)
    worker.stop()
    recorded, rate = sf.read(directory / "processed_reference.wav", dtype="float32")
    assert rate == 48_000
    assert recorded.shape == (1024,)
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["processed_reference_latency_samples"] == 768
    replayed = tmp_path / "spatial-replayed.wav"
    cli._replay(
        SimpleNamespace(session=directory, mode=None, strength=None, profile=None, output=replayed)
    )
    report = json.loads(capsys.readouterr().out)
    assert report["recording_state_restored"] is True
    assert report["max_abs_difference"] < 1e-7


def test_full_sni_records_adaptive_stage_before_spectral_filter(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live.sd, "InputStream", FakeInputStream)
    rng = np.random.default_rng(912)
    voice = rng.normal(0, 0.08, 4096).astype(np.float32)
    profile = calibrate_voice(voice, 0.25 * voice, 48_000)
    worker = live.AudioWorker(
        0, 0, 1, SNIConfig(mode="full-sni", voice_protection=False), profile=profile
    )
    worker.start()
    directory = tmp_path / "full-session"
    worker.start_recording(directory)
    assert worker.stream is not None
    adaptive_blocks = []
    for start in range(0, 1024, 256):
        pair = np.column_stack((voice[start : start + 256], 0.25 * voice[start : start + 256]))
        worker.stream.callback(pair, 256, None, None)
        frame = worker.frames.get(timeout=2)
        adaptive_blocks.append(frame.adaptive_output)
    worker.stop()
    recorded, rate = sf.read(directory / "adaptive_output.wav", dtype="float32")
    assert rate == 48_000
    np.testing.assert_array_equal(recorded, np.concatenate(adaptive_blocks))
    assert json.loads((directory / "metadata.json").read_text())[
        "adaptive_output_latency_samples"
    ] == 768
