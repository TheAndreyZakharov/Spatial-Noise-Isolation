"""Desktop panel for reproducible saved-config comparisons and parameter sweeps."""

import json
from datetime import datetime
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import SNIConfig
from .benchmark_viewer import BenchmarkViewer, _BenchmarkTask, _export_report
from .calibration import AcousticProfile
from .config_store import load_config
from .experiments.sweep import (
    SWEEP_PARAMETERS,
    compare_configurations,
    expand_variants,
    load_session_target,
)


class _SweepTask(_BenchmarkTask):
    def __init__(
        self, session: Path, clean: Path, output: Path, start_s: float,
        duration_s: float, profile: Path | None, configs: list[Path],
        parameter: str | None, values: list[float] | None,
    ) -> None:
        super().__init__(session, clean, output, start_s, duration_s, profile)
        self.configs = configs
        self.parameter = parameter
        self.values = values

    def run(self) -> None:
        try:
            primary, reference, clean, rate, start_frame = load_session_target(
                self.session, self.clean, self.start_s, self.duration_s
            )
            named = (
                [(path.stem, load_config(path)) for path in self.configs]
                if self.configs else [("default", SNIConfig(sample_rate=rate))]
            )
            variants = expand_variants(named, self.parameter, self.values)
            profile = AcousticProfile.load(self.profile) if self.profile is not None else None
            report = compare_configurations(primary, reference, clean, rate, variants, profile)
            report.update({
                "session": str(self.session), "clean_target": str(self.clean),
                "start_frame": start_frame, "config_files": [str(p) for p in self.configs],
                "parameter": self.parameter, "values": self.values,
                "profile": str(self.profile) if self.profile is not None else None,
            })
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            exports = _export_report(report, self.output)
            self.signals.completed.emit((report, self.output, exports))
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class SweepViewer(BenchmarkViewer):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.configs: list[Path] = []
        self.title.setText("Configuration comparison and parameter sweep")
        self.note.setText(
            "Each variant processes the same session excerpt with fresh DSP state. Quality scores "
            "require a clean mono reference with matching rate, duration, and alignment. "
            "Spatial modes also require a profile."
        )
        layout = self.layout()
        assert isinstance(layout, QtWidgets.QVBoxLayout)
        config_row = QtWidgets.QHBoxLayout()
        self.choose_configs_button = QtWidgets.QPushButton("Choose configurations…")
        self.choose_configs_button.clicked.connect(self._choose_configs)
        config_row.addWidget(self.choose_configs_button)
        self.configs_label = QtWidgets.QLabel("Default: NLMS")
        self.configs_label.setWordWrap(True)
        config_row.addWidget(self.configs_label, stretch=1)
        layout.insertLayout(5, config_row)

        parameter_row = QtWidgets.QHBoxLayout()
        parameter_row.addWidget(QtWidgets.QLabel("Parameter"))
        self.parameter = QtWidgets.QComboBox()
        self.parameter.addItem("Compare configurations only", None)
        for name in SWEEP_PARAMETERS:
            self.parameter.addItem(name, name)
        parameter_row.addWidget(self.parameter)
        parameter_row.addWidget(QtWidgets.QLabel("Comma-separated values"))
        self.values = QtWidgets.QLineEdit()
        self.values.setPlaceholderText("Example: 0.2, 0.5, 0.8")
        self.values.setEnabled(False)
        self.parameter.currentIndexChanged.connect(
            lambda _index: self.values.setEnabled(self.parameter.currentData() is not None)
        )
        parameter_row.addWidget(self.values, stretch=1)
        layout.insertLayout(6, parameter_row)
        self.run_button.setText("Compare configurations and save…")
        self.chart.setTitle("Quality by configuration · higher is better")
        self.table.setHorizontalHeaderLabels(("Configuration", "SNR, dB", "SI-SDR, dB"))

    def _choose_configs(self) -> None:
        selected, _filter = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Choose DSP configurations", str(Path.home()), "JSON (*.json)"
        )
        if selected:
            self.configs = [Path(path) for path in selected]
            self.configs_label.setText(", ".join(path.name for path in self.configs))

    def run(self) -> None:
        if self.session is None or self.clean is None or self._task is not None:
            return
        parameter = self.parameter.currentData()
        values = None
        if parameter is not None:
            try:
                values = [float(value.strip()) for value in self.values.text().split(",")]
            except ValueError as exc:
                self.status.setText(f"Invalid parameter values: {exc}")
                return
        default = (
            Path.home() / "Library/Application Support/SpatialNoiseIsolation/reports"
            / f"sweep-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        )
        selected, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save comparison report", str(default), "JSON (*.json)"
        )
        if not selected:
            return
        output = Path(selected)
        if output.suffix.lower() != ".json":
            self.status.setText("Report file must use the .json extension")
            return
        task = _SweepTask(
            self.session, self.clean, output, self.start_time.value(),
            self.duration.value(), self.profile, self.configs.copy(), parameter, values,
        )
        task.signals.completed.connect(self._on_completed)
        task.signals.failed.connect(self._on_failed)
        self._task = task
        self.run_button.setEnabled(False)
        self.status.setText("Processing variants and generating reports…")
        QtCore.QThreadPool.globalInstance().start(task)
