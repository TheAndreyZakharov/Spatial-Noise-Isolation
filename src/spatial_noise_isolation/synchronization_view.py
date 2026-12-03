"""Read-only live synchronization diagnostics for the two input channels."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from .analysis.snapshot import AnalysisSnapshot


@dataclass(frozen=True, slots=True)
class LagTrend:
    """Observed lag trend; source motion can produce the same slope as clock drift."""

    apparent_ppm: float
    fit_r_squared: float
    duration_s: float
    observations: int


class LagHistory:
    def __init__(self, max_seconds: float = 30.0, min_confidence: float = 5.0) -> None:
        self.max_seconds = max_seconds
        self.min_confidence = min_confidence
        self.points: deque[tuple[float, float]] = deque()

    def clear(self) -> None:
        self.points.clear()

    def add(self, time_s: float, lag_samples: float, confidence: float) -> None:
        if not np.isfinite(time_s) or not np.isfinite(lag_samples):
            return
        if self.points and time_s <= self.points[-1][0]:
            return
        while self.points and time_s - self.points[0][0] > self.max_seconds:
            self.points.popleft()
        if np.isfinite(confidence) and confidence >= self.min_confidence:
            self.points.append((time_s, lag_samples))

    def trend(self, sample_rate: int) -> LagTrend | None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if len(self.points) < 8:
            return None
        samples = np.asarray(self.points, dtype=np.float64)
        times = samples[:, 0] - samples[0, 0]
        duration = float(times[-1])
        if duration < 2:
            return None
        lags = samples[:, 1]
        slope, intercept = np.polyfit(times, lags, 1)
        fitted = slope * times + intercept
        total = float(np.sum((lags - lags.mean()) ** 2))
        residual = float(np.sum((lags - fitted) ** 2))
        fit = 1 - residual / total if total > 1e-12 else 1.0
        return LagTrend(float(slope * 1_000_000 / sample_rate), fit, duration, len(lags))


class SynchronizationView(QtWidgets.QWidget):
    """Correlations, lag confidence, and an explicitly observational lag trend."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.history = LagHistory()
        layout = QtWidgets.QVBoxLayout(self)
        heading = QtWidgets.QLabel("Microphone synchronization")
        heading.setStyleSheet("font-size: 20px; font-weight: 600; padding: 4px;")
        layout.addWidget(heading)
        lag_controls = QtWidgets.QHBoxLayout()
        lag_controls.addWidget(QtWidgets.QLabel("Reference input offset"))
        self.lag_ms = QtWidgets.QDoubleSpinBox()
        self.lag_ms.setRange(-30, 30)
        self.lag_ms.setDecimals(3)
        self.lag_ms.setSingleStep(0.1)
        self.lag_ms.setSuffix(" ms")
        self.lag_ms.setToolTip(
            "Positive values delay the primary input; negative values delay the reference. "
            "Changes are ramped during live capture."
        )
        lag_controls.addWidget(self.lag_ms)
        lag_controls.addStretch()
        layout.addLayout(lag_controls)
        self.summary = QtWidgets.QLabel("Waiting for signal")
        self.summary.setStyleSheet("font-size: 16px; padding: 8px;")
        layout.addWidget(self.summary)
        self.residual = QtWidgets.QLabel("Residual offset after alignment: —")
        self.residual.setStyleSheet("font-size: 15px; color: #8bcb81; padding: 4px;")
        layout.addWidget(self.residual)
        grid = QtWidgets.QGridLayout()
        self.correlation = pg.PlotWidget(title="Normalized correlation")
        self.gcc = pg.PlotWidget(title="GCC-PHAT")
        self.lag_plot = pg.PlotWidget(title="Reliable delay estimates")
        for plot in (self.correlation, self.gcc, self.lag_plot):
            plot.showGrid(x=True, y=True, alpha=0.18)
        self.correlation.setLabel("bottom", "Offset", units="ms")
        self.correlation.setLabel("left", "Correlation")
        self.correlation.setXRange(-20, 20)
        self.gcc.setLabel("bottom", "Reference lag", units="ms")
        self.gcc.setLabel("left", "PHAT")
        self.gcc.setXRange(-50, 50)
        self.lag_plot.setLabel("bottom", "Time", units="s")
        self.lag_plot.setLabel("left", "Reference lag", units="ms")
        self.lag_plot.setXRange(-30, 0)
        self.correlation_curve = self.correlation.plot(pen=pg.mkPen("#50d5e8", width=1.5))
        self.gcc.addLegend()
        self.gcc_curve = self.gcc.plot(pen=pg.mkPen("#e86aae", width=1.5), name="Before")
        self.aligned_gcc_curve = self.gcc.plot(
            pen=pg.mkPen("#8bcb81", width=1.5), name="After"
        )
        self.lag_curve = self.lag_plot.plot(
            pen=pg.mkPen("#a886f4", width=1.5),
            symbol="o",
            symbolSize=4,
            symbolBrush="#a886f4",
        )
        for curve in (
            self.correlation_curve,
            self.gcc_curve,
            self.aligned_gcc_curve,
            self.lag_curve,
        ):
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
        grid.addWidget(self.correlation, 0, 0)
        grid.addWidget(self.gcc, 0, 1)
        grid.addWidget(self.lag_plot, 1, 0, 1, 2)
        layout.addLayout(grid, stretch=1)
        note = QtWidgets.QLabel(
            "Positive lag means the reference receives shared sound later than the primary. "
            "A changing source position can look like clock drift in a live recording. "
            "The offset above is applied smoothly at block boundaries; "
            "automatic peak tracking is off."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

    def reset(self) -> None:
        self.history.clear()
        self.summary.setText("Waiting for signal")
        self.residual.setText("Residual offset after alignment: —")
        for curve in (
            self.correlation_curve, self.gcc_curve, self.aligned_gcc_curve, self.lag_curve
        ):
            curve.setData([], [])

    def update_snapshot(
        self,
        snapshot: AnalysisSnapshot,
        sample_rate: int,
        time_s: float,
        aligned_snapshot: AnalysisSnapshot | None = None,
    ) -> None:
        self.correlation_curve.setData(
            snapshot.correlation_lags * 1000 / sample_rate, snapshot.correlation
        )
        self.gcc_curve.setData(snapshot.gcc_lags * 1000 / sample_rate, snapshot.gcc_correlation)
        if aligned_snapshot is not None:
            self.aligned_gcc_curve.setData(
                aligned_snapshot.gcc_lags * 1000 / sample_rate,
                aligned_snapshot.gcc_correlation,
            )
            residual_ms = aligned_snapshot.reference_lag_samples * 1000 / sample_rate
            self.residual.setText(
                f"Residual offset: {residual_ms:+.3f} ms "
                f"({aligned_snapshot.reference_lag_samples:+.2f} samples) · "
                f"confidence {aligned_snapshot.delay_confidence:.1f}"
            )
        else:
            self.aligned_gcc_curve.setData([], [])
            self.residual.setText("Residual offset: no correction applied")
        self.history.add(time_s, snapshot.reference_lag_samples, snapshot.delay_confidence)
        if self.history.points:
            points = np.asarray(self.history.points, dtype=np.float64)
            self.lag_curve.setData(
                points[:, 0] - points[-1, 0], points[:, 1] * 1000 / sample_rate
            )
        lag_ms = snapshot.reference_lag_samples * 1000 / sample_rate
        reliable = snapshot.delay_confidence >= self.history.min_confidence
        status = "reliable estimate" if reliable else "low confidence"
        trend = self.history.trend(sample_rate)
        trend_text = "trend: not enough reliable samples"
        if trend is not None:
            trend_text = (
                f"observed trend {trend.apparent_ppm:+.1f} ppm over {trend.duration_s:.1f} s "
                f"· R² {trend.fit_r_squared:.2f}"
            )
        self.summary.setText(
            f"Reference lag {lag_ms:+.3f} ms ({snapshot.reference_lag_samples:+.2f} samples) "
            f"· confidence {snapshot.delay_confidence:.1f}: {status} · {trend_text}"
        )
