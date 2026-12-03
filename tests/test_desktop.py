import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


def test_tab_switching_keeps_independent_capture_monitor_and_recording_alive(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    from spatial_noise_isolation import SNIConfig, desktop
    from spatial_noise_isolation.audio.live import AudioWorker
    from spatial_noise_isolation.audio.output import OutputSink

    class Input:
        def __init__(self, *, callback, **kwargs):
            self.callback = callback
            self.active = False

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def close(self):
            pass

    monkeypatch.setattr(desktop.sd, "InputStream", Input)
    monkeypatch.setattr(OutputSink, "start", lambda self: None)
    monkeypatch.setattr(OutputSink, "stop", lambda self: None)
    submitted = []
    monkeypatch.setattr(OutputSink, "submit", lambda self, samples: submitted.append(len(samples)))
    monkeypatch.setattr(
        desktop, "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    worker = AudioWorker(3, 0, 0, SNIConfig(mode="bypass"), reference_device=7, monitor_device=9)
    worker.start()
    worker.start_recording(tmp_path / "session")
    window.worker = worker
    finished = threading.Event()

    def feed():
        block = 0
        signal = np.linspace(-0.1, 0.1, 256, dtype=np.float32)[:, None]
        while not finished.is_set():
            # Bursts with changing reported latency reproduced the original clock regression.
            for _ in range(6):
                adc = 3 + block * 256 / 48_000
                for stream in (worker.stream, worker.reference_stream):
                    stream.callback(
                        signal, 256,
                        SimpleNamespace(inputBufferAdcTime=adc,
                                        currentTime=adc + 0.005 + (block % 3) * 0.001),
                        None,
                    )
                block += 1
            finished.wait(6 * 256 / 48_000)

    producer = threading.Thread(target=feed)
    producer.start()
    try:
        window.show()
        for _ in range(2):
            for page in (window.analysis_page, window.synchronization_view,
                         window.diagnostics_page, window.stages_view, window.live_page):
                before = worker._processed_samples
                window.tabs.setCurrentWidget(page)
                loop = QtCore.QEventLoop()
                QtCore.QTimer.singleShot(180, loop.quit)
                loop.exec()
                assert worker.thread.is_alive()
                assert worker.error is None
                assert worker._processed_samples > before
                assert not window._display_error_reported
        assert submitted
    finally:
        finished.set()
        producer.join(timeout=2)
        window.close()
    assert worker.recorder is None
    recorded, _ = sf.read(tmp_path / "session/processed.wav")
    assert recorded.size > 48_000
    assert app is not None


def test_gui_frame_drain_is_bounded() -> None:
    from queue import Queue

    from spatial_noise_isolation.desktop import _take_ui_frames

    frames = Queue()
    for value in range(12):
        frames.put(value)

    assert _take_ui_frames(frames, limit=8) == list(range(8))
    assert frames.qsize() == 4


def test_ui_history_appends_a_batch_without_losing_order() -> None:
    from spatial_noise_isolation.desktop import _append_history

    history = np.zeros(8, dtype=np.float32)
    _append_history(history, [np.array([1, 2, 3]), np.array([4, 5, 6, 7])])

    np.testing.assert_array_equal(history, [0, 1, 2, 3, 4, 5, 6, 7])


def test_live_analysis_runs_off_the_gui_thread(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import desktop

    original = desktop.analyze_recent

    def slow_analysis(*args):
        time.sleep(0.15)
        return original(*args)

    monkeypatch.setattr(desktop, "analyze_recent", slow_analysis)
    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    random = np.random.default_rng(7)
    window.history[:] = random.normal(size=window.history.shape)
    window.tabs.setCurrentWidget(window.analysis_page)

    started = time.monotonic()
    window._update_analysis(48_000, show_synchronization=False)
    elapsed = time.monotonic() - started

    assert elapsed < 0.1
    future = window._analysis_future
    assert future is not None
    future.result(timeout=2)
    window._update_analysis(48_000, show_synchronization=False)
    assert window._analysis_future is None
    window.close()
    assert application is not None


def test_device_page_separates_aggregate_blackhole_and_headphones(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import desktop

    records = [
        {
            "index": 0,
            "name": "SNI Aggregate",
            "input_channels": 3,
            "output_channels": 0,
            "tested_input_rates": [48_000],
            "is_blackhole": False,
        },
        {
            "index": 1,
            "name": "BlackHole 2ch",
            "input_channels": 2,
            "output_channels": 2,
            "tested_input_rates": [48_000],
            "tested_output_rates": [48_000],
            "is_blackhole": True,
        },
        {
            "index": 2,
            "name": "Headphones",
            "input_channels": 0,
            "output_channels": 2,
            "tested_output_rates": [48_000],
            "is_blackhole": False,
        },
    ]
    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {
            "devices": records,
            "physical_input_candidates": [records[0]],
            "combined_input_candidates": [records[0]],
            "messages": [],
        },
    )
    monkeypatch.setattr(
        desktop.sd,
        "query_devices",
        lambda index: {"max_input_channels": records[index]["input_channels"]},
    )

    def check_input_settings(*, device, channels, samplerate, dtype):
        assert device == 0
        assert dtype == "float32"
        if channels == 3 and samplerate == 48_000:
            raise desktop.sd.PortAudioError("48 kHz unavailable for channel 2")

    monkeypatch.setattr(desktop.sd, "check_input_settings", check_input_settings)
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    assert window.device.count() == 1
    assert window.device.currentData() == 0
    assert not hasattr(window, "virtual_output")
    assert window.headphone_output.itemData(1) == 2
    assert window.device_table.rowCount() == 3
    assert window.tabs.tabText(3) == "Devices & setup"
    assert window.primary_channel.value() == 0
    assert window.reference_channel.value() == 2
    assert window.rate.count() == 1
    window.reference_channel.setValue(1)
    assert window.rate.count() == 2
    window.reference_channel.setValue(2)
    assert window.rate.count() == 1
    assert window.rate.currentData() == 44_100
    window.close()
    assert application is not None


def test_desktop_selects_two_independent_microphone_devices(
    monkeypatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import desktop

    records = [
        {
            "index": index,
            "name": name,
            "input_channels": 2,
            "output_channels": 0,
            "tested_input_rates": [48_000],
            "is_blackhole": False,
        }
        for index, name in ((2, "MIC_TEST"), (4, "USB Audio CODEC"))
    ]
    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {
            "devices": records,
            "physical_input_candidates": records,
            "combined_input_candidates": [],
            "messages": [],
        },
    )
    monkeypatch.setattr(
        desktop.sd,
        "query_devices",
        lambda index: {"max_input_channels": records[0 if index == 2 else 1]["input_channels"]},
    )
    monkeypatch.setattr(
        desktop.sd,
        "check_input_settings",
        lambda **_kwargs: None,
    )
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    assert window.device.count() == 2
    assert window.device.currentData() == 4
    assert window.reference_device.currentData() == 2
    assert window.toggle.isEnabled()
    assert window.primary_channel.value() == 0
    assert window.reference_channel.value() == 0
    assert "no Aggregate Device" in window.device_notice.text()
    window.close()
    assert application is not None


def test_clean_voice_calibration_finishes_in_background(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets

    from spatial_noise_isolation import desktop

    rng = np.random.default_rng(107)
    voice = rng.normal(0, 0.1, 4096).astype(np.float32)
    recording = tmp_path / "recording"
    recording.mkdir()
    sf.write(recording / "primary.wav", voice, 48_000, subtype="FLOAT")
    sf.write(recording / "reference.wav", 0.2 * voice, 48_000, subtype="FLOAT")
    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    monkeypatch.setattr(desktop, "profile_directory", lambda: tmp_path / "profiles")
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory", lambda *_args: str(recording)
    )
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    window._make_profile()
    task = window._calibration_task
    assert task is not None
    loop = QtCore.QEventLoop()
    task.signals.completed.connect(loop.quit)
    task.signals.failed.connect(loop.quit)
    QtCore.QTimer.singleShot(3000, loop.quit)
    loop.exec()
    assert window.profile is not None
    assert "voice-band coherence" in window.profile_quality.text()
    assert len(list((tmp_path / "profiles").glob("*.json"))) == 1
    assert window._calibration_task is None
    window.close()
    assert application is not None


def test_desktop_saves_loads_and_validates_full_dsp_settings(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import desktop
    from spatial_noise_isolation.config_store import load_config

    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    monkeypatch.setattr(desktop, "config_directory", lambda: tmp_path / "configs")
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *_args: ("room_a", True))
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    window.mode.setCurrentText("manual-subtraction")
    window.strength.setValue(7500)
    window.config_editor.reference_gain.setValue(0.7)
    window.config_editor.voice_protection.setChecked(False)
    window._save_config()
    saved = tmp_path / "configs/room_a.json"
    assert saved.is_file()
    assert load_config(saved) == window._build_config()
    window._reset_config()
    assert window.mode.currentText() == "nlms"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *_args: (str(saved), "JSON (*.json)"),
    )
    window._load_config()
    assert window.mode.currentText() == "manual-subtraction"
    assert window.strength.value() == 7500
    assert window.config_editor.reference_gain.value() == 0.7
    assert not window.config_editor.voice_protection.isChecked()
    window.mode.setCurrentText("wiener")
    window.config_editor.block_size.setValue(512)
    with pytest.raises(ValueError, match="block_size == hop_size"):
        window._build_config()
    window.close()
    assert application is not None


def test_live_mode_selector_queues_switch_and_rejects_missing_profile(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import SNIConfig, desktop

    monkeypatch.setattr(
        desktop, "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()

    class FakeWorker:
        config = SNIConfig(mode="nlms")
        requested: list[str] = []

        def set_mode(self, mode: str) -> None:
            if mode == "full-sni":
                raise ValueError("Spatial modes require a profile")
            self.requested.append(mode)

    worker = FakeWorker()
    window.worker = worker  # type: ignore[assignment]
    window._set_capture_controls_enabled(False)
    assert window.mode.isEnabled()
    window.mode.setCurrentText("bypass")
    assert worker.requested == ["bypass"]
    window.mode.setCurrentText("full-sni")
    assert window.mode.currentText() == "nlms"
    assert "Cannot switch mode" in window.status.text()
    window.worker = None
    window.close()
    assert app is not None


def test_synchronization_control_updates_live_worker_without_disabling_it(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import SNIConfig, desktop

    monkeypatch.setattr(
        desktop,
        "inspect_devices",
        lambda: {"devices": [], "combined_input_candidates": [], "messages": []},
    )
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = desktop.MainWindow()
    received = []
    window.worker = SimpleNamespace(
        config=SNIConfig(), set_input_lag_samples=lambda value: received.append(value)
    )
    window._set_capture_controls_enabled(False)
    assert window.synchronization_view.lag_ms.isEnabled()
    window.synchronization_view.lag_ms.setValue(0.5)
    assert received == [24.0]
    window.worker = None
    window.close()
    assert application is not None
