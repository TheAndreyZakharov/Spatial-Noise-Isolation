import json
import sys

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation import SNIConfig
from spatial_noise_isolation.cli import main
from spatial_noise_isolation.experiments.sweep import (
    compare_configurations,
    expand_variants,
    load_session_target,
)


def _signals(length: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(57)
    clean = rng.normal(0, 0.06, length).astype(np.float32)
    reference = rng.normal(0, 0.03, length).astype(np.float32)
    return clean + 0.6 * reference, reference, clean


def test_sweep_compares_fresh_full_configs_and_improvement() -> None:
    primary, reference, clean = _signals()
    variants = [
        ("bypass", SNIConfig(mode="bypass")),
        ("subtract", SNIConfig(
            mode="manual-subtraction", reference_gain=0.6,
            suppression_strength=1.0, voice_protection=False,
        )),
    ]
    report = compare_configurations(primary, reference, clean, 48_000, variants)
    assert report["results"][0]["snr_db"] == pytest.approx(report["input_snr_db"])
    assert float(report["results"][1]["snr_db"]) > float(report["input_snr_db"]) + 30
    assert report["results"][1]["configuration"]["reference_gain"] == 0.6
    assert report["results"][1]["processing_ms_p95"] >= 0
    assert report["results"][1]["real_time_factor"] >= 0


def test_sweep_rejects_bad_variants_and_mismatched_audio() -> None:
    config = SNIConfig()
    variants = expand_variants([("one", config)], "filter_length", [128, 256])
    assert [variant.filter_length for _, variant in variants] == [128, 256]
    with pytest.raises(ValueError, match="integer"):
        expand_variants([("one", config)], "filter_length", [128.5])
    with pytest.raises(ValueError, match="unique"):
        expand_variants([("one", config)], "adaptation_rate", [0.1, 0.1])
    with pytest.raises(ValueError, match="uniquely named"):
        expand_variants([("one", config), ("one", config)])
    with pytest.raises(ValueError, match="Unsupported"):
        expand_variants([("one", config)], "mode", [1])
    primary, reference, clean = _signals()
    with pytest.raises(ValueError, match="equal finite"):
        compare_configurations(primary, reference[:-1], clean, 48_000, variants)
    with pytest.raises(ValueError, match="sample rate"):
        compare_configurations(primary, reference, clean, 44_100, variants)


def test_sweep_reads_matching_session_excerpt(tmp_path) -> None:
    primary, reference, clean = _signals()
    session = tmp_path / "session"
    session.mkdir()
    for name, samples in (
        ("primary", primary), ("reference", reference), ("processed", primary)
    ):
        sf.write(session / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    target = tmp_path / "clean.wav"
    sf.write(target, clean, 48_000, subtype="FLOAT")
    excerpt = load_session_target(session, target, 0.01, 0.02)
    assert excerpt[3:] == (48_000, 480)
    np.testing.assert_array_equal(excerpt[0], primary[480:1440])
    np.testing.assert_array_equal(excerpt[2], clean[480:1440])
    sf.write(target, clean[:-1], 48_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="match the session"):
        load_session_target(session, target, 0, 0.01)


def test_sweep_cli_exports_named_config_comparison(tmp_path, monkeypatch) -> None:
    primary, reference, clean = _signals()
    for name, samples in (
        ("primary", primary), ("reference", reference), ("clean", clean)
    ):
        sf.write(tmp_path / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    config = tmp_path / "subtract.json"
    config.write_text(json.dumps({
        "mode": "manual-subtraction", "reference_gain": 0.5
    }))
    report = tmp_path / "sweep.json"
    monkeypatch.setattr(sys, "argv", [
        "sni", "sweep", "--primary", str(tmp_path / "primary.wav"),
        "--reference", str(tmp_path / "reference.wav"),
        "--clean", str(tmp_path / "clean.wav"),
        "--config", str(config), "--parameter", "reference_gain",
        "--values", "0.5", "0.6", "--output", str(report),
    ])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    data = json.loads(report.read_text())
    assert len(data["results"]) == 2
    assert data["results"][1]["mode"] == "subtract · reference_gain=0.6"
    assert float(data["results"][1]["snr_db"]) > float(data["results"][0]["snr_db"])
    for suffix in (".csv", ".md", ".html", ".png", ".svg"):
        assert report.with_suffix(suffix).is_file()


def test_sweep_panel_runs_in_background_and_displays_variants(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets

    from spatial_noise_isolation import sweep_viewer as module

    primary, reference, clean = _signals(1024)
    session = tmp_path / "session"
    session.mkdir()
    for name, samples in (
        ("primary", primary), ("reference", reference), ("processed", primary)
    ):
        sf.write(session / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    target = tmp_path / "clean.wav"
    sf.write(target, clean, 48_000, subtype="FLOAT")
    report_path = tmp_path / "sweep.json"
    monkeypatch.setattr(module, "_export_report", lambda *_args: [])
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        lambda *_args: (str(report_path), "JSON (*.json)"),
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = module.SweepViewer()
    panel.session = session
    panel.clean = target
    panel.parameter.setCurrentText("reference_gain")
    panel.values.setText("0.5, 0.6")
    panel._update_ready()
    panel.run()
    task = panel._task
    assert task is not None
    loop = QtCore.QEventLoop()
    task.signals.completed.connect(loop.quit)
    task.signals.failed.connect(loop.quit)
    QtCore.QTimer.singleShot(3000, loop.quit)
    loop.exec()
    assert panel._task is None
    assert panel.table.rowCount() == 3
    assert json.loads(report_path.read_text())["parameter"] == "reference_gain"
    panel.close()
    assert app is not None
