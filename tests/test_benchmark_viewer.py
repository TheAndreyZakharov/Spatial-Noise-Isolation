import json

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.experiments.benchmark import compare_session_segment


def test_session_benchmark_uses_aligned_clean_excerpt(tmp_path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    rng = np.random.default_rng(315)
    clean = rng.normal(0, 0.06, 2048).astype(np.float32)
    noise = rng.normal(0, 0.01, 2048).astype(np.float32)
    for name, samples in (
        ("primary", clean + noise),
        ("reference", noise),
        ("processed", clean + noise),
    ):
        sf.write(session / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    clean_path = tmp_path / "clean.wav"
    sf.write(clean_path, clean, 48_000, subtype="FLOAT")
    report = compare_session_segment(session, clean_path, 0.01, 0.02)
    assert report["start_frame"] == 480
    assert report["samples"] == 960
    assert len(report["results"]) == 8
    assert report["results"][0]["snr_db"] == pytest.approx(report["input_snr_db"])
    sf.write(clean_path, clean[:1000], 48_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="match the session"):
        compare_session_segment(session, clean_path, 0, 0.01)


def test_benchmark_panel_runs_in_background_and_renders_report(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets

    from spatial_noise_isolation import benchmark_viewer as module

    report = {
        "sample_rate": 48_000,
        "samples": 960,
        "input_snr_db": 10.0,
        "input_si_sdr_db": 9.0,
        "results": [
            {"mode": "bypass", "snr_db": 10.0, "si_sdr_db": 9.0},
            {"mode": "nlms", "snr_db": 15.0, "si_sdr_db": 14.0},
        ],
    }
    observed = []

    def compare(session, clean, start_s, duration_s, profile):
        observed.append((session, clean, start_s, duration_s, profile))
        return report

    monkeypatch.setattr(module, "compare_session_segment", compare)
    monkeypatch.setattr(module, "_export_report", lambda *_args: [])
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(output), "JSON (*.json)"),
    )
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = module.BenchmarkViewer()
    panel.session = tmp_path / "session"
    panel.clean = tmp_path / "clean.wav"
    panel._update_ready()
    assert panel.run_button.isEnabled()
    panel.run()
    task = panel._task
    assert task is not None
    loop = QtCore.QEventLoop()
    task.signals.completed.connect(loop.quit)
    task.signals.failed.connect(loop.quit)
    QtCore.QTimer.singleShot(3000, loop.quit)
    loop.exec()
    assert observed == [(panel.session, panel.clean, 0.0, 3.0, None)]
    assert json.loads(output.read_text())["samples"] == 960
    assert panel.table.rowCount() == 3
    assert panel.table.item(2, 0).text() == "nlms"
    assert panel.run_button.isEnabled()
    assert "Report:" in panel.status.text()
    panel.close()
    assert application is not None
