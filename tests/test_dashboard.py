import numpy as np
import pytest


def test_live_dashboard_shows_measured_levels_and_stream_health(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from spatial_noise_isolation import SNIConfig
    from spatial_noise_isolation.audio.live import AudioWorker, Frame
    from spatial_noise_isolation.dashboard import LiveDashboard

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dashboard = LiveDashboard()
    worker = AudioWorker(0, 0, 1, SNIConfig(mode="bypass"))
    samples = np.zeros(256, dtype=np.float32)
    frame = Frame(
        samples,
        samples,
        samples,
        samples,
        samples,
        samples,
        -12.0,
        -30.0,
        -6.0,
        primary_peak_dbfs=0.0,
        reference_peak_dbfs=-18.0,
        output_peak_dbfs=-2.0,
        speech_confidence=0.75,
        estimated_noise_dbfs=-28.0,
    )
    dashboard.update_frame(frame, worker)
    assert dashboard.rms_bars[0].format() == "-12.0 dBFS"
    assert dashboard.peak_bars[0].format() == "0.0 dBFS"
    assert dashboard.clip_labels[0].text() == "Clipping: YES"
    assert dashboard.level_history[0, -1] == -12.0
    assert "0.75" in dashboard.signal_status.text()
    assert "input dropouts 0" in dashboard.stream_status.text()
    dashboard.close()
    assert application is not None
