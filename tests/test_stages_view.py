import numpy as np

from spatial_noise_isolation.audio.live import Frame


def test_stages_view_tracks_actual_processed_reference_and_clears_it(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from spatial_noise_isolation.stages_view import StagesView

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    view = StagesView()
    view.reset(48_000)
    signal = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    frame = Frame(signal, signal, signal, signal, signal, signal, -20, -20, -20)
    frame.processed_reference = signal.copy()
    frame.adaptive_output = signal.copy()
    view.ingest(frame)
    view.refresh(48_000)
    np.testing.assert_allclose(view.wave_history[1, -256:], signal)
    np.testing.assert_allclose(view.wave_history[3, -256:], signal)
    assert "active" in view.status.text()
    frame.processed_reference = np.empty(0, dtype=np.float32)
    frame.adaptive_output = np.empty(0, dtype=np.float32)
    view.ingest(frame)
    assert "unavailable" in view.status.text()
    assert not np.any(view.wave_history[1])
    assert not np.any(view.wave_history[3])
    assert np.all(view.spectra[0] == -100)
    view.close()
    assert app is not None
