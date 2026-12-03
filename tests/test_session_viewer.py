import json

import numpy as np
import pytest
import soundfile as sf


def test_session_viewer_loads_excerpt_without_playing_automatically(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets

    from spatial_noise_isolation.session_viewer import SessionViewer

    values = np.linspace(-0.2, 0.2, 2048, dtype=np.float32)
    for name in ("primary", "reference", "processed", "removed"):
        sf.write(tmp_path / f"{name}.wav", values, 48_000, subtype="FLOAT")
    (tmp_path / "metadata.json").write_text(json.dumps({
        "mode": "nlms", "latency_samples": 0,
        "mode_events": [{
            "sample_index": 256, "mode": "wiener", "latency_samples": 768,
        }],
        "parameter_events": [{
            "sample_index": 512, "suppression_strength": 0.5,
        }],
    }))
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    viewer = SessionViewer(lambda: None)
    viewer.open_session(tmp_path)
    task = viewer._tasks[1]
    loop = QtCore.QEventLoop()
    task.signals.loaded.connect(loop.quit)
    task.signals.failed.connect(loop.quit)
    QtCore.QTimer.singleShot(2000, loop.quit)
    loop.exec()
    assert viewer.segment is not None
    assert viewer.segment.tracks["processed"].size == 2048
    assert viewer.reader is not None
    assert viewer.reader.duration_s == 2048 / 48_000
    assert viewer.play_button.isEnabled()
    assert viewer.events_table.rowCount() == 3
    assert viewer.events_table.item(1, 1).text() == "Mode"
    assert viewer.events_table.item(1, 2).text() == "wiener"
    viewer.play()
    assert "Select headphones" in viewer.status.text()
    exported = tmp_path / "two-mics.flac"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args: (str(exported), "Audio (*.flac)"),
    )
    viewer.export_tracks.setCurrentIndex(3)
    viewer.export_format.setCurrentIndex(4)
    viewer.export()
    export_task = viewer._export_task
    assert export_task is not None
    export_loop = QtCore.QEventLoop()
    export_task.signals.completed.connect(export_loop.quit)
    export_task.signals.failed.connect(export_loop.quit)
    QtCore.QTimer.singleShot(2000, export_loop.quit)
    export_loop.exec()
    assert sf.info(exported).channels == 2
    assert "Exported" in viewer.status.text()
    viewer.open_session(tmp_path / "missing")
    failed_task = viewer._tasks[2]
    failed_loop = QtCore.QEventLoop()
    failed_task.signals.failed.connect(failed_loop.quit)
    QtCore.QTimer.singleShot(2000, failed_loop.quit)
    failed_loop.exec()
    assert viewer.segment is None
    assert not viewer.play_button.isEnabled()
    assert not viewer.export_button.isEnabled()
    viewer.close()
    assert application is not None
