import numpy as np
import pytest

from spatial_noise_isolation.synchronization_view import LagHistory


def test_lag_history_reports_observed_slope_only_from_confident_samples() -> None:
    history = LagHistory()
    for second in range(12):
        history.add(float(second), 7 + 48_000 * 120e-6 * second, 8)
        history.add(second + 0.1, 1000, 1)
    trend = history.trend(48_000)
    assert trend is not None
    assert trend.apparent_ppm == pytest.approx(120)
    assert trend.fit_r_squared == pytest.approx(1)
    assert trend.observations == 12
    assert len(history.points) == 12
    history.clear()
    assert history.trend(48_000) is None


def test_lag_history_needs_time_span_and_discards_stale_points() -> None:
    history = LagHistory(max_seconds=3)
    for index in range(8):
        history.add(index * 0.1, float(index), 7)
    assert history.trend(48_000) is None
    history.add(5, 20, 7)
    assert len(history.points) == 1
    history.add(float("nan"), 30, 7)
    history.add(4, 30, 7)
    assert len(history.points) == 1
    with pytest.raises(ValueError):
        history.trend(0)


def test_synchronization_view_displays_lag_without_claiming_clock_drift(monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from spatial_noise_isolation.analysis.snapshot import analyze_recent
    from spatial_noise_isolation.synchronization_view import SynchronizationView

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rng = np.random.default_rng(601)
    primary = rng.normal(0, 0.1, 4096)
    reference = np.pad(primary[:-9], (9, 0))
    snapshot = analyze_recent(primary, reference, primary, 48_000)
    aligned_snapshot = analyze_recent(primary, primary, primary, 48_000)
    view = SynchronizationView()
    view.update_snapshot(snapshot, 48_000, 1.0, aligned_snapshot)
    assert "+9.00 samples" in view.summary.text()
    assert "+0.00 samples" in view.residual.text()
    assert "not enough reliable samples" in view.summary.text()
    view.reset()
    assert view.summary.text() == "Waiting for signal"
    view.close()
    assert app is not None
