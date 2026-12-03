"""Nonblocking, clean-target benchmark panel for recorded sessions."""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .experiments.benchmark import compare_session_segment


def _export_report(report: dict[str, Any], path: Path) -> list[Path]:
    # Matplotlib import and font-cache setup can be slow; keep them off the UI thread.
    from .experiments.reports import export_benchmark_report

    return export_benchmark_report(report, path)


class _BenchmarkSignals(QtCore.QObject):
    completed = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class _BenchmarkTask(QtCore.QRunnable):
    def __init__(
        self,
        session: Path,
        clean: Path,
        output: Path,
        start_s: float,
        duration_s: float,
        profile: Path | None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.session = session
        self.clean = clean
        self.output = output
        self.start_s = start_s
        self.duration_s = duration_s
        self.profile = profile
        self.signals = _BenchmarkSignals()

    def run(self) -> None:
        try:
            report = compare_session_segment(
                self.session, self.clean, self.start_s, self.duration_s, self.profile
            )
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            exports = _export_report(report, self.output)
            self.signals.completed.emit((report, self.output, exports))
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class BenchmarkViewer(QtWidgets.QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.session: Path | None = None
        self.clean: Path | None = None
        self.profile: Path | None = None
        self._task: _BenchmarkTask | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 14, 8, 8)
        self.title = QtWidgets.QLabel("Processing mode benchmark")
        self.title.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(self.title)
        self.note = QtWidgets.QLabel(
            "A clean mono reference is required and must match the session sample rate, duration, "
            "and alignment. Without it SNR and SI-SDR cannot be computed. Every mode processes "
            "the same selected excerpt."
        )
        self.note.setWordWrap(True)
        layout.addWidget(self.note)

        self.session_label = QtWidgets.QLabel("None")
        self.clean_label = QtWidgets.QLabel("None")
        self.profile_label = QtWidgets.QLabel("None")
        for caption, label, callback in (
            ("Session", self.session_label, self._choose_session),
            ("Clean reference", self.clean_label, self._choose_clean),
            ("Spatial profile", self.profile_label, self._choose_profile),
        ):
            row = QtWidgets.QHBoxLayout()
            button = QtWidgets.QPushButton(f"Choose {caption}")
            button.clicked.connect(callback)
            label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setWordWrap(True)
            row.addWidget(button)
            row.addWidget(label, stretch=1)
            layout.addLayout(row)

        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(QtWidgets.QLabel("Start"))
        self.start_time = QtWidgets.QDoubleSpinBox()
        self.start_time.setRange(0, 1_000_000)
        self.start_time.setSuffix(" s")
        actions.addWidget(self.start_time)
        actions.addWidget(QtWidgets.QLabel("Duration"))
        self.duration = QtWidgets.QDoubleSpinBox()
        self.duration.setRange(0.1, 10)
        self.duration.setValue(3)
        self.duration.setSuffix(" s")
        actions.addWidget(self.duration)
        self.run_button = QtWidgets.QPushButton("Run benchmark and save report…")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.run)
        actions.addWidget(self.run_button)
        actions.addStretch()
        layout.addLayout(actions)
        self.status = QtWidgets.QLabel("Choose a session and clean reference")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.chart = pg.PlotWidget(title="Quality by mode · higher is better")
        self.chart.setLabel("left", "Metric", units="dB")
        self.chart.showGrid(x=True, y=True, alpha=0.2)
        self.chart.setYRange(-20, 40)
        self.chart.addLegend()
        self.snr_curve = self.chart.plot(
            pen=pg.mkPen("#50d5e8", width=2),
            symbol="o",
            symbolBrush="#50d5e8",
            name="SNR",
        )
        self.sisdr_curve = self.chart.plot(
            pen=pg.mkPen("#e86aae", width=2),
            symbol="t",
            symbolBrush="#e86aae",
            name="SI-SDR",
        )
        layout.addWidget(self.chart, stretch=2)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("Mode", "SNR, dB", "SI-SDR, dB"))
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, stretch=1)

    def _choose_session(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose session", str(Path.home())
        )
        if selected:
            self.session = Path(selected)
            self.session_label.setText(selected)
            self._update_ready()

    def _choose_clean(self) -> None:
        selected, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose clean reference", str(Path.home()), "Audio (*.wav *.flac)"
        )
        if selected:
            self.clean = Path(selected)
            self.clean_label.setText(selected)
            self._update_ready()

    def _choose_profile(self) -> None:
        selected, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose acoustic profile", str(Path.home()), "JSON (*.json)"
        )
        if selected:
            self.profile = Path(selected)
            self.profile_label.setText(selected)

    def _update_ready(self) -> None:
        self.run_button.setEnabled(
            self.session is not None and self.clean is not None and self._task is None
        )

    def run(self) -> None:
        if self.session is None or self.clean is None or self._task is not None:
            return
        default = (
            Path.home()
            / "Library/Application Support/SpatialNoiseIsolation/reports"
            / f"benchmark-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        )
        selected, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save benchmark report", str(default), "JSON (*.json)"
        )
        if not selected:
            return
        output = Path(selected)
        if output.suffix.lower() != ".json":
            self.status.setText("Report file must use the .json extension")
            return
        task = _BenchmarkTask(
            self.session,
            self.clean,
            output,
            self.start_time.value(),
            self.duration.value(),
            self.profile,
        )
        task.signals.completed.connect(self._on_completed)
        task.signals.failed.connect(self._on_failed)
        self._task = task
        self.run_button.setEnabled(False)
        self.status.setText("Processing excerpt and generating reports…")
        QtCore.QThreadPool.globalInstance().start(task)

    @staticmethod
    def _finite(value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float("nan")
        return number if math.isfinite(number) else float("nan")

    def _on_completed(self, payload: object) -> None:
        report, output, exports = cast(tuple[dict[str, Any], Path, list[Path]], payload)
        self._task = None
        self._update_ready()
        rows = [
            ("Input", report["input_snr_db"], report["input_si_sdr_db"]),
            *((row["mode"], row["snr_db"], row["si_sdr_db"]) for row in report["results"]),
        ]
        self.table.setRowCount(len(rows))
        for index, values in enumerate(rows):
            for column, value in enumerate(values):
                self.table.setItem(index, column, QtWidgets.QTableWidgetItem(str(value)))
        self.chart.getAxis("bottom").setTicks(
            [[(index, str(row[0])) for index, row in enumerate(rows)]]
        )
        self.chart.setXRange(-0.5, len(rows) - 0.5, padding=0)
        x = np.arange(len(rows))
        self.snr_curve.setData(x, [self._finite(row[1]) for row in rows])
        self.sisdr_curve.setData(x, [self._finite(row[2]) for row in rows])
        self.status.setText(
            f"Report: {output} · compared {len(report['results'])} modes · "
            f"exported {len(exports)} charts and tables"
        )

    def _on_failed(self, message: str) -> None:
        self._task = None
        self._update_ready()
        self.status.setText(f"Benchmark failed: {message}")
