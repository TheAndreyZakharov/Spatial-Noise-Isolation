"""Local PySide6 live monitor. Audio acquisition and DSP run off the GUI thread."""

import json
import logging
import queue
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import cast

import numpy as np
import pyqtgraph as pg
import sounddevice as sd
from PySide6 import QtCore, QtGui, QtWidgets

from . import SNIConfig
from .analysis.snapshot import AnalysisSnapshot, analyze_recent
from .audio.devices import inspect_devices
from .audio.live import AudioWorker, Frame
from .audio.monitor import MonitorSource
from .benchmark_viewer import BenchmarkViewer
from .calibration import AcousticProfile
from .calibration_task import CalibrationTask
from .config import Mode
from .config_editor import ConfigEditor
from .config_store import config_directory, load_config, save_named_config
from .dashboard import LiveDashboard
from .logging_setup import configure_logging, log_directory, log_event
from .profiles import profile_directory
from .session_viewer import SessionViewer
from .stages_view import StagesView
from .sweep_viewer import SweepViewer
from .synchronization_view import SynchronizationView
from .system_info import system_report


def _take_ui_frames(frames: queue.Queue[Frame], limit: int = 8) -> list[Frame]:
    """Bound GUI work per timer tick so a busy producer cannot starve the event loop."""
    result = []
    for _ in range(limit):
        try:
            result.append(frames.get_nowait())
        except queue.Empty:
            break
    return result


def _optimize_curve(curve: pg.PlotDataItem) -> None:
    """Keep continuously updated plots clipped and decimated to visible pixels."""
    curve.setClipToView(True)
    curve.setDownsampling(auto=True, method="peak")


def _append_history(history: np.ndarray, chunks: list[np.ndarray]) -> None:
    available = [chunk for chunk in chunks if chunk.size]
    if not available:
        return
    samples = np.concatenate(available)
    length = min(samples.size, history.size)
    history[:-length] = history[length:]
    history[-length:] = samples[-length:]


def _analyze_snapshots(
    primary: np.ndarray,
    reference: np.ndarray,
    output: np.ndarray,
    sample_rate: int,
    synchronized: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[AnalysisSnapshot, AnalysisSnapshot | None]:
    """Run expensive spectral/correlation analysis away from Qt's event loop."""
    result = analyze_recent(primary, reference, output, sample_rate)
    aligned_result = None
    if synchronized is not None:
        aligned_result = analyze_recent(synchronized[0], synchronized[1], output, sample_rate)
    return result, aligned_result


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Spatial Noise Isolation · Live Monitor")
        self.resize(1400, 900)
        self.worker: AudioWorker | None = None
        self.profile: AcousticProfile | None = None
        self._calibration_task: CalibrationTask | None = None
        self._fallback_sample_rate = 48_000
        self._selected_primary_device: int | None = None
        self._selected_reference_device: int | None = None
        self.history = np.zeros((4, 4096), dtype=np.float32)
        self.synchronized_history = np.zeros((2, 4096), dtype=np.float32)
        self.spectra = np.full((3, 256, 200), -100, dtype=np.float32)
        self._display_error_reported = False
        self._last_visual_update = 0.0
        self._last_slow_ui_log = 0.0
        self.setStyleSheet(
            "QMainWindow, QWidget { background: #111421; color: #eef0fa; }"
            "QComboBox, QSpinBox { color: #f4f6ff; background: #22283a;"
            "border: 1px solid #46516f;"
            "border-radius: 6px; padding: 6px; min-height: 24px; }"
            "QPushButton { color: #f7f8ff; background: #303a56; border: 1px solid #627193;"
            "border-radius: 7px; padding: 7px 11px; min-height: 28px; font-weight: 550; }"
            "QPushButton:hover { color: #ffffff; background: #3e4d70; border-color: #8598c2; }"
            "QPushButton:pressed { background: #1e5a86; border-color: #49b6ed; }"
            "QPushButton:disabled { color: #9299ad; background: #202536; border-color: #343b50; }"
            "QComboBox QAbstractItemView { color: #f4f6ff; background: #202638;"
            "selection-background-color: #276a9b; selection-color: #ffffff; }"
            "QTabWidget::pane { border: 1px solid #39425b; top: -1px; }"
            "QTabBar::tab { color: #d5daea; background: #22283a; border: 1px solid #39425b;"
            "padding: 8px 12px; margin-right: 2px; }"
            "QTabBar::tab:selected { color: #ffffff; background: #236c9e;"
            "border-color: #51b9ed; font-weight: 600; }"
            "QTabBar::tab:!selected:hover { color: #ffffff; background: #394563; }"
            "QTableWidget, QTextBrowser { background: #171b2a; color: #eef0fa;"
            "border: 1px solid #3a435f; }"
            "QLabel#title { font-size: 24px; font-weight: 650; }"
        )
        pg.setConfigOptions(background="#171b2a", foreground="#b9c1dc", antialias=False)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(20, 16, 20, 16)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Spatial Noise Isolation")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()
        self.status = QtWidgets.QLabel("Waiting for audio device")
        header.addWidget(self.status)
        layout.addLayout(header)

        microphones = QtWidgets.QHBoxLayout()
        self.device = QtWidgets.QComboBox()
        self.device.setToolTip("Physical input device carrying the K688 through the UMC22")
        self.device.currentIndexChanged.connect(self._update_device_settings)
        self.reference_device = QtWidgets.QComboBox()
        self.reference_device.setToolTip("Physical input device carrying the room microphone")
        self.reference_device.currentIndexChanged.connect(self._update_device_settings)
        microphones.addWidget(QtWidgets.QLabel("K688 device"))
        microphones.addWidget(self.device, stretch=1)
        microphones.addWidget(QtWidgets.QLabel("K670 device"))
        microphones.addWidget(self.reference_device, stretch=1)
        layout.addLayout(microphones)

        controls = QtWidgets.QHBoxLayout()
        self.rate = QtWidgets.QComboBox()
        self.primary_channel = QtWidgets.QSpinBox()
        self.primary_channel.setToolTip(
            "Active mono input for the K688 through UMC22. "
            "The other interface channel may be silent."
        )
        self.reference_channel = QtWidgets.QSpinBox()
        self.reference_channel.setToolTip("Mono input channel on the selected K670 device")
        self.primary_channel.valueChanged.connect(self._update_sample_rates)
        self.reference_channel.valueChanged.connect(self._update_sample_rates)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(
            [
                "bypass",
                "manual-subtraction",
                "lms",
                "nlms",
                "leaky-nlms",
                "fdaf",
                "wiener",
                "spectral-subtraction",
                "spatial-reference",
                "full-sni",
            ]
        )
        self.mode.setCurrentText("nlms")
        self.mode.currentTextChanged.connect(self._mode_changed)
        self.refresh = QtWidgets.QPushButton("Refresh devices")
        self.refresh.clicked.connect(self._refresh_devices)
        self.toggle = QtWidgets.QPushButton("Start capture")
        self.toggle.clicked.connect(self._toggle)
        self.record = QtWidgets.QPushButton("Start recording")
        self.record.setEnabled(False)
        self.record.clicked.connect(self._toggle_recording)
        for caption, widget in (
            ("Sample rate", self.rate),
            ("K688 input", self.primary_channel),
            ("K670 input", self.reference_channel),
            ("Mode", self.mode),
        ):
            controls.addWidget(QtWidgets.QLabel(caption))
            controls.addWidget(widget)
        controls.addWidget(self.refresh)
        controls.addWidget(self.toggle)
        layout.addLayout(controls)
        input_hint = QtWidgets.QLabel(
            "Choose each physical microphone device separately. SNI opens two local input streams, "
            "aligns their timestamps, and compensates small clock-rate differences. "
            "The K688 uses one UMC22 channel as mono; confirm both live graphs."
        )
        input_hint.setWordWrap(True)
        layout.addWidget(input_hint)
        outputs = QtWidgets.QHBoxLayout()
        self.headphone_output = QtWidgets.QComboBox()
        self.monitor_source = QtWidgets.QComboBox()
        for label, value in (
            ("Processed output", "processed"),
            ("K688 input", "primary"),
            ("K670 input", "reference"),
            ("Aligned K688", "aligned_primary"),
            ("Estimated noise", "estimated_noise"),
            ("Removed signal", "removed"),
        ):
            self.monitor_source.addItem(label, value)
        self.monitor_source.currentIndexChanged.connect(self._select_monitor_source)
        outputs.addWidget(QtWidgets.QLabel("Headphones"))
        outputs.addWidget(self.headphone_output)
        outputs.addWidget(QtWidgets.QLabel("Monitor"))
        outputs.addWidget(self.monitor_source)
        self.ab_toggle = QtWidgets.QPushButton("A/B")
        self.ab_toggle.setToolTip(
            "Switch headphone monitoring between aligned input and processed output"
        )
        self.ab_toggle.clicked.connect(self._toggle_ab)
        outputs.addWidget(self.ab_toggle)
        self.match_level = QtWidgets.QCheckBox("Match loudness")
        self.match_level.toggled.connect(self._match_level_changed)
        outputs.addWidget(self.match_level)
        outputs.addStretch()
        layout.addLayout(outputs)
        recording_controls = QtWidgets.QHBoxLayout()
        recording_controls.addWidget(self.record)
        recording_controls.addWidget(
            QtWidgets.QLabel(
                "Records raw inputs, aligned audio, estimated noise, output, and removed signal"
            )
        )
        recording_controls.addStretch()
        layout.addLayout(recording_controls)
        calibration_controls = QtWidgets.QHBoxLayout()
        self.make_profile = QtWidgets.QPushButton("Calibrate from recording")
        self.make_profile.setToolTip(
            "Choose a recording containing your voice only, with minimal background noise."
        )
        self.make_profile.clicked.connect(self._make_profile)
        self.load_profile = QtWidgets.QPushButton("Load profile")
        self.load_profile.clicked.connect(self._load_profile)
        self.profile_label = QtWidgets.QLabel("Profile: none")
        calibration_controls.addWidget(self.make_profile)
        calibration_controls.addWidget(self.load_profile)
        calibration_controls.addWidget(self.profile_label)
        calibration_controls.addWidget(QtWidgets.QLabel("Start"))
        self.calibration_start = QtWidgets.QDoubleSpinBox()
        self.calibration_start.setRange(0, 1_000_000)
        self.calibration_start.setSuffix(" s")
        calibration_controls.addWidget(self.calibration_start)
        calibration_controls.addWidget(QtWidgets.QLabel("Duration"))
        self.calibration_duration = QtWidgets.QDoubleSpinBox()
        self.calibration_duration.setRange(0.1, 30)
        self.calibration_duration.setValue(10)
        self.calibration_duration.setSuffix(" s")
        calibration_controls.addWidget(self.calibration_duration)
        calibration_controls.addStretch()
        layout.addLayout(calibration_controls)
        self.profile_quality = QtWidgets.QLabel("Profile quality: no profile selected")
        self.profile_quality.setWordWrap(True)
        self.profile_quality.setStyleSheet("color: #aeb8d1; padding: 2px;")
        layout.addWidget(self.profile_quality)

        processing_controls = QtWidgets.QHBoxLayout()
        processing_controls.addWidget(QtWidgets.QLabel("Suppression strength"))
        self.strength = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.strength.setRange(0, 10_000)
        self.strength.setValue(8_000)
        self.strength.setMaximumWidth(240)
        self.strength_label = QtWidgets.QLabel("80.00 %")
        self.strength.valueChanged.connect(self._strength_changed)
        processing_controls.addWidget(self.strength)
        processing_controls.addWidget(self.strength_label)
        processing_controls.addStretch()
        layout.addLayout(processing_controls)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, stretch=1)
        live_page = QtWidgets.QWidget()
        self.live_page = live_page
        live_layout = QtWidgets.QVBoxLayout(live_page)
        live_layout.setContentsMargins(0, 8, 0, 0)
        self.tabs.addTab(live_page, "Monitor")
        live_tabs = QtWidgets.QTabWidget()
        self.live_tabs = live_tabs
        wave_page = QtWidgets.QWidget()
        self.wave_page = wave_page
        wave_page_layout = QtWidgets.QVBoxLayout(wave_page)
        spectrogram_page = QtWidgets.QWidget()
        self.spectrogram_page = spectrogram_page
        spectrogram_page_layout = QtWidgets.QVBoxLayout(spectrogram_page)
        live_tabs.addTab(wave_page, "Waveforms")
        live_tabs.addTab(spectrogram_page, "Spectrograms")
        live_layout.addWidget(live_tabs, stretch=1)

        waves = QtWidgets.QGridLayout()
        self.curves = []
        self.wave_plots = []
        for index, (name, color) in enumerate(
            (
                ("K688 input", "#50d5e8"),
                ("K670 input", "#e86aae"),
                ("Processed output", "#e8bb61"),
                ("Removed signal · aligned difference", "#a886f4"),
            )
        ):
            plot = pg.PlotWidget(title=name)
            plot.setLabel("left", "Amplitude", units="FS")
            plot.setLabel("bottom", "Time", units="s")
            plot.setYRange(-1, 1)
            plot.showGrid(x=True, y=True, alpha=0.15)
            curve = plot.plot(pen=pg.mkPen(color, width=1.5))
            _optimize_curve(curve)
            self.curves.append(curve)
            self.wave_plots.append(plot)
            waves.addWidget(plot, index // 2, index % 2)
        self.overlay = pg.PlotWidget(title="Microphone comparison · shared scale")
        self.overlay.showGrid(x=True, y=True, alpha=0.15)
        self.overlay.setYRange(-1, 1)
        self.overlay_curves = (
            self.overlay.plot(pen=pg.mkPen("#50d5e8", width=1.2)),
            self.overlay.plot(pen=pg.mkPen("#e86aae", width=1.2)),
        )
        for curve in self.overlay_curves:
            _optimize_curve(curve)
        waves.addWidget(self.overlay, 2, 0, 1, 2)
        wave_page_layout.addLayout(waves, stretch=1)

        heatmaps = QtWidgets.QHBoxLayout()
        self.images = []
        self.heatmap_plots = []
        colors = pg.ColorMap(
            [0.0, 0.25, 0.55, 0.8, 1.0],
            ["#110e25", "#522474", "#a34293", "#e15a69", "#ffcb82"],
        )
        for index, name in enumerate(
            ("K688 spectrogram", "K670 spectrogram", "Output spectrogram")
        ):
            plot = pg.PlotWidget(title=name)
            plot.setLabel("left", "Frequency", units="Hz")
            plot.setLabel("bottom", "History", units="frames")
            image = pg.ImageItem(axisOrder="row-major")
            image.setColorMap(colors)
            image.setImage(self.spectra[index], autoLevels=False, levels=(-90, 35))
            image.setRect(QtCore.QRectF(-200, 0, 200, 24_000))
            plot.addItem(image)
            plot.setXRange(-200, 0, padding=0)
            plot.setYRange(0, 24_000, padding=0)
            self.images.append(image)
            self.heatmap_plots.append(plot)
            heatmaps.addWidget(plot)
        spectrogram_page_layout.addLayout(heatmaps, stretch=1)

        analysis_page = QtWidgets.QWidget()
        self.analysis_page = analysis_page
        analysis_layout = QtWidgets.QGridLayout(analysis_page)
        analysis_layout.setContentsMargins(0, 8, 0, 0)
        analysis_index = self.tabs.addTab(analysis_page, "Analysis")
        self.tabs.setTabToolTip(analysis_index, "Spectral and spatial analysis")
        self.analysis_plots = []
        for index, (plot_title, ylabel) in enumerate(
            (
                ("Input and output spectra", "Level, dBFS"),
                ("Inter-channel correlation", "Correlation"),
                ("Spectral coherence", "Coherence"),
                ("Inter-channel phase", "Phase, rad"),
                ("GCC-PHAT · delay estimate", "Correlation"),
                ("Relative delay history", "Delay, ms"),
            )
        ):
            plot = pg.PlotWidget(title=plot_title)
            plot.setLabel("left", ylabel)
            if index in (1, 4):
                plot.setLabel("bottom", "Delay", units="ms")
            elif index == 5:
                plot.setLabel("bottom", "Recent estimates")
            else:
                plot.setLabel("bottom", "Frequency", units="Hz")
            plot.showGrid(x=True, y=True, alpha=0.15)
            if index not in (1, 4, 5):
                plot.setXRange(0, 8000)
            elif index == 1:
                plot.setXRange(-20, 20)
            elif index == 4:
                plot.setXRange(-50, 50)
            else:
                plot.setXRange(-200, 0)
            if index == 2:
                plot.setYRange(0, 1)
            if index == 3:
                plot.setYRange(-np.pi, np.pi)
            self.analysis_plots.append(plot)
            analysis_layout.addWidget(plot, index // 2, index % 2)
        self.spectrum_curves = (
            self.analysis_plots[0].plot(pen=pg.mkPen("#50d5e8", width=1.4)),
            self.analysis_plots[0].plot(pen=pg.mkPen("#e86aae", width=1.4)),
            self.analysis_plots[0].plot(pen=pg.mkPen("#e8bb61", width=1.4)),
        )
        self.correlation_curve = self.analysis_plots[1].plot(pen=pg.mkPen("#50d5e8", width=1.4))
        self.coherence_curve = self.analysis_plots[2].plot(pen=pg.mkPen("#a886f4", width=1.5))
        self.phase_curve = self.analysis_plots[3].plot(pen=pg.mkPen("#e86aae", width=1.4))
        self.gcc_curve = self.analysis_plots[4].plot(pen=pg.mkPen("#e8bb61", width=1.4))
        self.delay_curve = self.analysis_plots[5].plot(pen=pg.mkPen("#a886f4", width=1.4))
        for curve in (
            *self.spectrum_curves,
            self.correlation_curve,
            self.coherence_curve,
            self.phase_curve,
            self.gcc_curve,
            self.delay_curve,
        ):
            _optimize_curve(curve)
        self.delay_history = np.full(200, np.nan, dtype=np.float32)
        self.analysis_ticks = 0
        self._analysis_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sni-analysis"
        )
        self._analysis_future: Future[tuple[AnalysisSnapshot, AnalysisSnapshot | None]] | None = (
            None
        )
        self._analysis_submitted_at = 0.0

        diagnostics_page = QtWidgets.QWidget()
        self.diagnostics_page = diagnostics_page
        diagnostics_layout = QtWidgets.QGridLayout(diagnostics_page)
        diagnostics_layout.setContentsMargins(0, 8, 0, 0)
        self.tabs.addTab(diagnostics_page, "DSP diagnostics")
        diagnostic_titles = (
            ("Adaptive filter taps", "Coefficient", "Time", "ms"),
            ("Filter frequency response", "Gain", "Frequency", "Hz"),
            ("Spectral mask", "Gain", "Frequency", "Hz"),
            ("Block processing time", "Time", "Recent blocks", None),
        )
        self.diagnostic_plots = []
        self.diagnostic_curves = []
        for index, (plot_title, y_label, x_label, x_units) in enumerate(diagnostic_titles):
            plot = pg.PlotWidget(title=plot_title)
            plot.setLabel("left", y_label)
            plot.setLabel("bottom", x_label, units=x_units)
            plot.showGrid(x=True, y=True, alpha=0.15)
            if index == 2:
                plot.setYRange(0, 1)
            if index == 0:
                plot.setXRange(0, 100)
            elif index in (1, 2):
                plot.setXRange(0, 24_000)
            else:
                plot.setXRange(-200, 0)
            curve = plot.plot(
                pen=pg.mkPen(("#50d5e8", "#e8bb61", "#a886f4", "#e86aae")[index], width=1.5)
            )
            _optimize_curve(curve)
            self.diagnostic_plots.append(plot)
            self.diagnostic_curves.append(curve)
            diagnostics_layout.addWidget(plot, index // 2, index % 2)
        self.processing_history = np.zeros(200, dtype=np.float32)

        devices_page = QtWidgets.QWidget()
        devices_layout = QtWidgets.QVBoxLayout(devices_page)
        devices_layout.setContentsMargins(0, 8, 0, 0)
        self.tabs.addTab(devices_page, "Devices & setup")
        self.device_notice = QtWidgets.QLabel()
        self.device_notice.setWordWrap(True)
        devices_layout.addWidget(self.device_notice)
        self.device_table = QtWidgets.QTableWidget(0, 6)
        self.device_table.setHorizontalHeaderLabels(
            ["Index", "Core Audio device", "Inputs", "Outputs", "48 kHz input", "48 kHz output"]
        )
        self.device_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.device_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.device_table.horizontalHeader().setStretchLastSection(True)
        self.device_table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        devices_layout.addWidget(self.device_table, stretch=2)
        guide = QtWidgets.QTextBrowser()
        guide.setMarkdown(
            "## Select both microphones\n"
            "Choose the **K688 device** (Behringer U-PHORIA UMC22) and the **K670 device** "
            "(USB FIFINE K670) separately in the main window. SNI opens and aligns both local "
            "streams; no Aggregate Device is required. Use 48 kHz when both devices support it. "
            "Check the channel numbers by speaking into each microphone and watching its graph.\n\n"
            "Select headphones in the main window for monitoring. Click **Start recording** "
            "to save audio locally. SNI does not send audio to other apps.\n\n"
            "If devices are missing, check the connection and macOS microphone permission, "
            "then restart SNI."
        )
        devices_layout.addWidget(guide, stretch=2)
        refresh_devices = QtWidgets.QPushButton("Refresh device list")
        refresh_devices.clicked.connect(self._refresh_devices)
        device_actions = QtWidgets.QHBoxLayout()
        device_actions.addWidget(refresh_devices)
        export_devices = QtWidgets.QPushButton("Export JSON report")
        export_devices.clicked.connect(self._export_device_report)
        device_actions.addWidget(export_devices)
        open_logs = QtWidgets.QPushButton("Open logs folder")
        open_logs.clicked.connect(self._open_log_folder)
        device_actions.addWidget(open_logs)
        devices_layout.addLayout(device_actions)
        self.log_path_label = QtWidgets.QLabel(f"Log file: {log_directory() / 'sni.jsonl'}")
        self.log_path_label.setWordWrap(True)
        self.log_path_label.setStyleSheet("color: #b9c1dc; padding: 4px;")
        devices_layout.addWidget(self.log_path_label)
        self.synchronization_view = SynchronizationView()
        self.synchronization_view.lag_ms.valueChanged.connect(self._input_lag_changed)
        self.tabs.addTab(self.synchronization_view, "Synchronization")
        self.stages_view = StagesView()
        self.tabs.addTab(self.stages_view, "DSP stages")
        self.session_viewer = SessionViewer(
            lambda: self.headphone_output.currentData() if self.worker is None else None
        )
        self.tabs.addTab(self.session_viewer, "Recordings")
        self.dashboard = LiveDashboard()
        self.tabs.addTab(self.dashboard, "Levels & stream")
        settings_page = QtWidgets.QWidget()
        self.settings_page = settings_page
        settings_layout = QtWidgets.QVBoxLayout(settings_page)
        self.config_editor = ConfigEditor()
        settings_layout.addWidget(self.config_editor)
        settings_buttons = QtWidgets.QHBoxLayout()
        self.save_settings = QtWidgets.QPushButton("Save settings…")
        self.save_settings.clicked.connect(self._save_config)
        self.load_settings = QtWidgets.QPushButton("Load settings…")
        self.load_settings.clicked.connect(self._load_config)
        self.reset_settings = QtWidgets.QPushButton("Reset defaults")
        self.reset_settings.clicked.connect(self._reset_config)
        for button in (self.save_settings, self.load_settings, self.reset_settings):
            settings_buttons.addWidget(button)
        settings_buttons.addStretch()
        settings_layout.addLayout(settings_buttons)
        self.tabs.addTab(settings_page, "DSP settings")
        self.benchmark_viewer = BenchmarkViewer()
        self.tabs.addTab(self.benchmark_viewer, "Benchmark")
        self.sweep_viewer = SweepViewer()
        self.tabs.addTab(self.sweep_viewer, "Parameter sweep")
        self.meters = QtWidgets.QLabel("Levels: —  |  Dropped blocks: 0")
        layout.addWidget(self.meters)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._update)
        self.timer.start()
        self._refresh_devices()

    def _refresh_devices(self) -> None:
        old_primary = self.device.currentData()
        old_reference = self.reference_device.currentData()
        self.device.blockSignals(True)
        self.reference_device.blockSignals(True)
        self.device.clear()
        self.reference_device.clear()
        self.headphone_output.clear()
        self.headphone_output.addItem("Monitoring off", None)
        try:
            report = inspect_devices()
            inputs = {
                item["index"]: item for item in report.get("physical_input_candidates", [])
            }
            self.device_table.setRowCount(len(report["devices"]))
            for row, info in enumerate(report["devices"]):
                index = info["index"]
                if index in inputs:
                    label = f"{index}: {info['name']} · {info['input_channels']} inputs"
                    self.device.addItem(label, index)
                    self.reference_device.addItem(label, index)
                if info["output_channels"] >= 2 and not info["is_blackhole"]:
                    label = f"{index}: {info['name']}"
                    self.headphone_output.addItem(label, index)
                values = (
                    index,
                    info["name"],
                    info["input_channels"],
                    info["output_channels"],
                    "Yes" if 48_000 in info.get("tested_input_rates", []) else "—",
                    "Yes" if 48_000 in info.get("tested_output_rates", []) else "—",
                )
                for column, value in enumerate(values):
                    self.device_table.setItem(row, column, QtWidgets.QTableWidgetItem(str(value)))
            if not inputs:
                self.device.addItem("No physical input found", None)
                self.reference_device.addItem("No physical input found", None)
            def restore_or_prefer(combo, previous, preferred, excluded=None):
                index = combo.findData(previous) if previous is not None else -1
                if index < 0:
                    for row in range(combo.count()):
                        device_index = combo.itemData(row)
                        name = str(combo.itemText(row)).casefold()
                        if device_index != excluded and any(token in name for token in preferred):
                            index = row
                            break
                if index < 0 and combo.count():
                    index = next(
                        (row for row in range(combo.count()) if combo.itemData(row) != excluded),
                        0,
                    )
                if index >= 0:
                    combo.setCurrentIndex(index)

            restore_or_prefer(
                self.device,
                old_primary,
                ("usb audio codec", "umc22", "behringer"),
            )
            restore_or_prefer(
                self.reference_device,
                old_reference,
                ("mic_test", "k670", "fifine"),
                excluded=self.device.currentData(),
            )
            self.device.blockSignals(False)
            self.reference_device.blockSignals(False)
            if len(inputs) >= 2:
                self.device_notice.setText(
                    "Select the K688 interface and K670 USB microphone separately. "
                    "SNI synchronizes their streams internally; no Aggregate Device is needed."
                )
            elif inputs:
                self.device_notice.setText(
                    "One physical input was found. Select a different device for each microphone "
                    "or choose separate channels on a multi-channel device."
                )
            else:
                self.device_notice.setText(
                    "No physical microphone inputs found. Check the connections and macOS access."
                )
            self._update_device_settings()
            available = (
                self.device.currentData() is not None
                and self.reference_device.currentData() is not None
                and self.rate.count() > 0
            )
            self.toggle.setEnabled(available)
            self.rate.setEnabled(available)
            self.primary_channel.setEnabled(available)
            self.reference_channel.setEnabled(available)
            self.status.setText("Ready to capture" if available else "Select two compatible inputs")
        except sd.PortAudioError as exc:
            self.device.blockSignals(False)
            self.reference_device.blockSignals(False)
            self.status.setText(f"Device error: {exc}")
            self.device_notice.setText(f"Device check failed: {exc}")

    def _export_device_report(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save diagnostic report",
            str(Path.home() / "sni-diagnostic.json"),
            "JSON (*.json)",
        )
        if not selected:
            return
        try:
            report = inspect_devices()
            report["system"] = system_report()
            Path(selected).write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except (OSError, sd.PortAudioError) as exc:
            self.status.setText(f"Could not save report: {exc}")
            return
        self.status.setText(f"Diagnostic report saved: {selected}")

    def _open_log_folder(self) -> None:
        path = log_directory()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.status.setText(f"Could not open log folder: {exc}")
            return
        opened = QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
        if not opened:
            self.status.setText(f"Open this log folder: {path}")

    def _update_device_settings(self) -> None:
        primary_index = self.device.currentData()
        reference_index = self.reference_device.currentData()
        if primary_index is None or reference_index is None:
            self._update_sample_rates()
            return
        try:
            primary_info = sd.query_devices(primary_index)
            reference_info = sd.query_devices(reference_index)
            controls = (
                (self.primary_channel, int(primary_info["max_input_channels"]) - 1),
                (self.reference_channel, int(reference_info["max_input_channels"]) - 1),
            )
            for control, channel_max in controls:
                control.blockSignals(True)
                control.setMaximum(max(0, channel_max))
            if primary_index != self._selected_primary_device:
                self.primary_channel.setValue(0)
                self._selected_primary_device = primary_index
            if reference_index != self._selected_reference_device:
                reference_max = int(reference_info["max_input_channels"]) - 1
                self.reference_channel.setValue(
                    min(2 if reference_index == primary_index else 0, max(0, reference_max))
                )
                self._selected_reference_device = reference_index
            if (
                primary_index == reference_index
                and self.reference_channel.value() == self.primary_channel.value()
            ):
                self.reference_channel.setValue(
                    1 if self.reference_channel.maximum() >= 1 else 0
                )
            for control, _ in controls:
                control.blockSignals(False)
            self._update_sample_rates()
        except sd.PortAudioError as exc:
            self.status.setText(f"Device error: {exc}")
            self.toggle.setEnabled(False)

    def _update_sample_rates(self) -> None:
        primary_index = self.device.currentData()
        reference_index = self.reference_device.currentData()
        self.rate.clear()
        if primary_index is None or reference_index is None:
            self.toggle.setEnabled(False)
            return
        for rate in (48_000, 44_100):
            try:
                if primary_index == reference_index:
                    required_channels = max(
                        self.primary_channel.value(), self.reference_channel.value()
                    ) + 1
                    sd.check_input_settings(
                        device=primary_index,
                        channels=required_channels,
                        samplerate=rate,
                        dtype="float32",
                    )
                else:
                    sd.check_input_settings(
                        device=primary_index,
                        channels=self.primary_channel.value() + 1,
                        samplerate=rate,
                        dtype="float32",
                    )
                    sd.check_input_settings(
                        device=reference_index,
                        channels=self.reference_channel.value() + 1,
                        samplerate=rate,
                        dtype="float32",
                    )
            except sd.PortAudioError:
                continue
            self.rate.addItem(f"{rate:,} Hz", rate)
        channel_mapping_valid = (
            primary_index != reference_index
            or self.primary_channel.value() != self.reference_channel.value()
        )
        self.toggle.setEnabled(self.rate.count() > 0 and channel_mapping_valid)
        if self.rate.count() == 0:
            self.status.setText("No supported 48 or 44.1 kHz sample rate")
        elif not channel_mapping_valid:
            self.status.setText("Choose different channels when using the same input device")

    def _toggle(self) -> None:
        if self.worker is not None:
            stopped = self.worker
            recording_directory = (
                stopped.recorder.directory if stopped.recorder is not None else None
            )
            stopped.stop()
            log_event(
                logging.INFO,
                "capture_stopped",
                "Desktop capture stopped",
                capture_dropouts=stopped.dropouts,
                output_underflows=stopped.output_underflows,
                output_overflows=stopped.output_overflows,
            )
            self.worker = None
            self.toggle.setText("Start capture")
            self.record.setText("Start recording")
            self.record.setEnabled(False)
            self._set_capture_controls_enabled(True)
            self.status.setText(f"Stopped: {stopped.error}" if stopped.error else "Stopped")
            if stopped.recording_error:
                self.status.setText(f"Recording error: {stopped.recording_error}")
            if recording_directory is not None:
                self.session_viewer.open_session(recording_directory)
            return
        try:
            config = self._build_config()
        except (ValueError, TypeError) as exc:
            self.status.setText(f"Invalid DSP settings: {exc}")
            self.tabs.setCurrentWidget(self.settings_page)
            return
        try:
            worker = AudioWorker(
                self.device.currentData(),
                self.primary_channel.value(),
                self.reference_channel.value(),
                config,
                output_devices=(),
                profile=self.profile,
                monitor_device=self.headphone_output.currentData(),
                monitor_source=cast(MonitorSource, self.monitor_source.currentData()),
                input_lag_samples=(
                    self.synchronization_view.lag_ms.value() * config.sample_rate / 1000
                ),
                reference_device=self.reference_device.currentData(),
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        try:
            worker.start()
        except (sd.PortAudioError, ValueError) as exc:
            self.status.setText(f"Could not start capture: {exc}")
            log_event(
                logging.ERROR,
                "capture_start_failed",
                "Audio capture could not start",
                error_type=type(exc).__name__,
                reason=str(exc),
            )
            return
        self.worker = worker
        self.history.fill(0)
        self.synchronized_history.fill(0)
        self.spectra.fill(-100)
        self.processing_history.fill(0)
        self.delay_history.fill(np.nan)
        self.synchronization_view.reset()
        self.stages_view.reset(config.sample_rate)
        log_event(
            logging.INFO,
            "capture_started",
            "Desktop capture started",
            device_index=worker.device,
            reference_device_index=worker.reference_device,
            sample_rate=config.sample_rate,
            block_size=config.block_size,
            mode=config.mode,
        )
        worker.set_monitor_level_matching(self.match_level.isChecked())
        self.wave_plots[0].setTitle(
            f"K688 input · device {worker.device}, channel {worker.channels[0]}"
        )
        self.wave_plots[1].setTitle(
            f"K670 input · device {worker.reference_device}, channel {worker.channels[1]}"
        )
        for image, plot in zip(self.images, self.heatmap_plots, strict=True):
            image.setRect(QtCore.QRectF(-200, 0, 200, config.sample_rate / 2))
            plot.setYRange(0, config.sample_rate / 2, padding=0)
        self.toggle.setText("Stop capture")
        self.record.setEnabled(True)
        self._set_capture_controls_enabled(False)
        self.status.setText("Capturing and processing")

    def _set_capture_controls_enabled(self, enabled: bool) -> None:
        for control in (
            self.device,
            self.reference_device,
            self.rate,
            self.primary_channel,
            self.reference_channel,
            self.headphone_output,
            self.refresh,
            self.make_profile,
            self.load_profile,
            self.calibration_start,
            self.calibration_duration,
            self.config_editor,
            self.save_settings,
            self.load_settings,
            self.reset_settings,
        ):
            control.setEnabled(
                enabled and (control is not self.make_profile or self._calibration_task is None)
            )

    def _select_monitor_source(self) -> None:
        if self.worker is not None:
            self.worker.select_monitor_source(
                cast(MonitorSource, self.monitor_source.currentData())
            )

    def _toggle_ab(self) -> None:
        if self.worker is None or self.worker.monitor_output is None:
            self.status.setText("Select headphones and start capture for A/B monitoring")
            return
        next_source = (
            "aligned_primary" if self.monitor_source.currentData() == "processed" else "processed"
        )
        self.monitor_source.setCurrentIndex(self.monitor_source.findData(next_source))

    def _match_level_changed(self, enabled: bool) -> None:
        if self.worker is not None:
            self.worker.set_monitor_level_matching(enabled)

    def _strength_changed(self, value: int) -> None:
        self.strength_label.setText(f"{value / 100:.2f} %")
        if self.worker is not None:
            self.worker.set_suppression_strength(value / 10_000)

    def _mode_changed(self, mode: str) -> None:
        if self.worker is None:
            return
        try:
            self.worker.set_mode(mode)
        except ValueError as exc:
            with QtCore.QSignalBlocker(self.mode):
                self.mode.setCurrentText(self.worker.config.mode)
            self.status.setText(f"Cannot switch mode: {exc}")
            log_event(
                logging.WARNING,
                "mode_rejected",
                "Processing mode change was rejected",
                mode_to=mode,
                reason=str(exc),
            )
            return
        log_event(logging.INFO, "mode_selected", "Processing mode selected", mode_to=mode)
        self.status.setText(f"Switching to {mode} at the next audio block")

    def _input_lag_changed(self, value_ms: float) -> None:
        if self.worker is not None:
            self.worker.set_input_lag_samples(value_ms * self.worker.config.sample_rate / 1000)
            self.status.setText(f"Input offset: {value_ms:+.3f} ms · ramping")

    def _build_config(self) -> SNIConfig:
        sample_rate = self.rate.currentData()
        return self.config_editor.build_config(
            int(sample_rate) if sample_rate is not None else self._fallback_sample_rate,
            cast(Mode, self.mode.currentText()),
            self.strength.value() / 10_000,
        )

    def _save_config(self) -> None:
        name, accepted = QtWidgets.QInputDialog.getText(
            self, "Save DSP settings", "Configuration name"
        )
        if not accepted:
            return
        try:
            path = save_named_config(self._build_config(), name, config_directory())
        except (OSError, ValueError) as exc:
            self.status.setText(f"Could not save settings: {exc}")
            return
        self.status.setText(f"Settings saved: {path}")

    def _load_config(self) -> None:
        selected, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load DSP settings", str(config_directory()), "JSON (*.json)"
        )
        if not selected:
            return
        try:
            config = load_config(Path(selected))
            self.config_editor.set_config(config)
        except (OSError, ValueError, TypeError) as exc:
            self.status.setText(f"Could not load settings: {exc}")
            return
        self._fallback_sample_rate = config.sample_rate
        self.mode.setCurrentText(config.mode)
        self.strength.setValue(round(config.suppression_strength * 10_000))
        index = self.rate.findData(config.sample_rate)
        if index >= 0:
            self.rate.setCurrentIndex(index)
            self.status.setText(f"Settings loaded: {selected}")
        else:
            self.status.setText(
                f"Settings loaded; {config.sample_rate} Hz is unavailable "
                "on the selected device"
            )

    def _reset_config(self) -> None:
        defaults = SNIConfig()
        self.config_editor.set_config(defaults)
        self._fallback_sample_rate = defaults.sample_rate
        self.mode.setCurrentText(defaults.mode)
        self.strength.setValue(round(defaults.suppression_strength * 10_000))
        index = self.rate.findData(defaults.sample_rate)
        if index >= 0:
            self.rate.setCurrentIndex(index)
        self.status.setText("DSP settings reset to defaults")

    def _load_profile(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose acoustic profile", str(Path.home()), "JSON (*.json)"
        )
        if not selected:
            return
        try:
            profile = AcousticProfile.load(Path(selected))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(f"Could not load profile: {exc}")
            return
        self.profile = profile
        self.profile_label.setText(f"Profile: {Path(selected).name}, {profile.sample_rate} Hz")
        self._show_profile_quality(profile)

    def _show_profile_quality(self, profile: AcousticProfile) -> None:
        descriptions = {
            "low_voice_band_coherence": "low voice-band coherence",
            "uncertain_delay": "uncertain delay estimate",
            "weak_reference": "reference voice is much quieter than primary",
            "possible_clipping": "possible clipping",
        }
        if profile.voice_band_coherence is None:
            message = "Profile quality: legacy format, measurements unavailable"
        else:
            warnings = [descriptions.get(flag, flag) for flag in profile.quality_flags]
            summary = f"voice-band coherence {profile.voice_band_coherence:.2f}"
            message = (
                f"Profile quality: {summary} · "
                + ("; ".join(warnings) if warnings else "no quality warnings")
            )
        self.profile_quality.setText(message)
        self.profile_quality.setStyleSheet(
            "color: #ffbe77; padding: 2px;"
            if profile.quality_flags
            else "color: #aeb8d1; padding: 2px;"
        )

    def _make_profile(self) -> None:
        if self._calibration_task is not None:
            return
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose clean voice recording", str(Path.home())
        )
        if not selected:
            return
        destination = (
            profile_directory() / f"voice-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json"
        )
        task = CalibrationTask(
            Path(selected),
            self.calibration_start.value(),
            self.calibration_duration.value(),
            destination,
        )
        task.signals.completed.connect(self._calibration_complete)
        task.signals.failed.connect(self._calibration_failed)
        self._calibration_task = task
        self.make_profile.setEnabled(False)
        self.status.setText("Calibrating selected excerpt…")
        QtCore.QThreadPool.globalInstance().start(task)

    def _calibration_complete(self, payload: object) -> None:
        profile, destination = cast(tuple[AcousticProfile, Path], payload)
        self._calibration_task = None
        self.make_profile.setEnabled(self.worker is None)
        self.profile = profile
        self.profile_label.setText(f"Profile: {destination.name}, {profile.sample_rate} Hz")
        self._show_profile_quality(profile)
        self.status.setText(f"Calibration saved: {destination}")

    def _calibration_failed(self, message: str) -> None:
        self._calibration_task = None
        self.make_profile.setEnabled(self.worker is None)
        self.status.setText(f"Calibration failed: {message}")

    def _toggle_recording(self) -> None:
        worker = self.worker
        if worker is None:
            return
        if worker.recorder is not None:
            directory = worker.stop_recording()
            self.record.setText("Start recording")
            if worker.recording_error:
                self.status.setText(f"Recording error: {worker.recording_error}")
            else:
                self.status.setText(f"Recording saved: {directory}")
            if directory is not None:
                self.session_viewer.open_session(directory)
                self.tabs.setCurrentWidget(self.session_viewer)
            return
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        directory = (
            Path.home() / "Library/Application Support/SpatialNoiseIsolation/recordings" / timestamp
        )
        try:
            worker.start_recording(directory)
        except (OSError, RuntimeError) as exc:
            self.status.setText(f"Recording error: {exc}")
            log_event(
                logging.ERROR,
                "recording_start_failed",
                "Local recording could not start",
                error_type=type(exc).__name__,
                reason=str(exc),
            )
            return
        self.record.setText("Stop recording")
        self.status.setText(f"Recording: {directory.name}")

    def _update(self) -> None:
        if self._display_error_reported:
            return
        started = time.perf_counter()
        try:
            self._update_once()
        except Exception as exc:
            self._display_error_reported = True
            log_event(
                logging.ERROR,
                "gui_update_failed",
                "Desktop display update failed",
                error_type=type(exc).__name__,
                reason=str(exc),
            )
            self.status.setText(f"Display error: {exc} · details are in the SNI log file")
        elapsed_ms = (time.perf_counter() - started) * 1000
        now = time.monotonic()
        if elapsed_ms >= 100 and now - self._last_slow_ui_log >= 1:
            page = self.tabs.tabText(self.tabs.currentIndex()) if hasattr(self, "tabs") else "setup"
            log_event(
                logging.WARNING,
                "gui_update_slow",
                "Desktop display update exceeded 100 ms",
                duration_ms=elapsed_ms,
                page=page,
            )
            self._last_slow_ui_log = now

    def _update_once(self) -> None:
        worker = self.worker
        if worker is None:
            return
        if worker.thread is not None and not worker.thread.is_alive() and not worker.error:
            worker.error = "Audio processing thread stopped unexpectedly; see the project log"
            log_event(logging.ERROR, "dsp_thread_stopped", worker.error)
        latest = None
        current_page = self.tabs.currentWidget()
        show_spectrograms = (
            current_page is self.live_page
            and self.live_tabs.currentWidget() is self.spectrogram_page
        )
        show_stages = current_page is self.stages_view
        show_synchronization = current_page is self.synchronization_view
        show_diagnostics = current_page is self.diagnostics_page
        frames = _take_ui_frames(worker.frames)
        if frames:
            latest = frames[-1]
            for index, name in enumerate(("primary", "reference", "output", "removed")):
                _append_history(self.history[index], [getattr(frame, name) for frame in frames])
            if show_synchronization:
                for index, name in enumerate(("synchronized_primary", "synchronized_reference")):
                    _append_history(
                        self.synchronized_history[index],
                        [getattr(frame, name) for frame in frames],
                    )
            if show_diagnostics:
                self.processing_history = np.roll(self.processing_history, -1)
                self.processing_history[-1] = latest.processing_ms
        if worker.error:
            error = worker.error
            self._toggle()
            self.status.setText(f"DSP error: {error}")
            return
        if worker.recorder is not None and worker.recorder.error is not None:
            directory = worker.stop_recording()
            self.record.setText("Start recording")
            self.status.setText(f"Recording error at {directory}: {worker.recording_error}")
            return
        if latest is None:
            return
        show_waveforms = (
            current_page is self.live_page and self.live_tabs.currentWidget() is self.wave_page
        )
        if current_page is self.analysis_page or show_synchronization:
            self._update_analysis(worker.config.sample_rate, show_synchronization)
        now = time.monotonic()
        refresh_interval = 0.03 if show_waveforms else 0.1
        if now - self._last_visual_update < refresh_interval:
            return
        self._last_visual_update = now
        if show_waveforms:
            x = np.arange(self.history.shape[1]) / worker.config.sample_rate
            for index, curve in enumerate(self.curves):
                curve.setData(x, self.history[index])
            for index, curve in enumerate(self.overlay_curves):
                curve.setData(x, self.history[index])
        elif show_spectrograms:
            for index, samples in enumerate((latest.primary, latest.reference, latest.output)):
                spectrum = np.fft.rfft(samples * np.hanning(len(samples)), n=512)
                magnitude = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-5))
                self.spectra[index] = np.roll(self.spectra[index], -1, axis=1)
                self.spectra[index, :, -1] = magnitude[1:257]
            for index, image in enumerate(self.images):
                image.setImage(self.spectra[index], autoLevels=False, levels=(-90, 35))
        if show_stages:
            self.stages_view.ingest(
                latest,
                update_spectra=self.stages_view.plot_tabs.currentWidget()
                is self.stages_view.plot_tabs.widget(1),
            )
            self.stages_view.refresh(worker.config.sample_rate)
        if show_diagnostics:
            taps = latest.filter_taps
            if taps.size:
                self.diagnostic_curves[0].setData(
                    np.arange(taps.size) * 1000 / worker.config.sample_rate, taps
                )
                response = np.fft.rfft(taps, n=max(1024, 2 * taps.size))
                frequencies = np.fft.rfftfreq(
                    max(1024, 2 * taps.size), 1 / worker.config.sample_rate
                )
                self.diagnostic_curves[1].setData(frequencies, np.abs(response))
            else:
                self.diagnostic_curves[0].setData([], [])
                self.diagnostic_curves[1].setData([], [])
            gain = latest.spectral_gain
            if gain.size:
                self.diagnostic_curves[2].setData(
                    np.linspace(0, worker.config.sample_rate / 2, gain.size), gain
                )
            else:
                self.diagnostic_curves[2].setData([], [])
            self.diagnostic_curves[3].setData(
                np.arange(-len(self.processing_history), 0), self.processing_history
            )
        if current_page is self.dashboard:
            self.dashboard.update_frame(latest, worker)
        self.meters.setText(
            f"K688 {latest.primary_dbfs:.1f} dBFS   ·   "
            f"K670 {latest.reference_dbfs:.1f} dBFS"
            f"   ·   Output {latest.output_dbfs:.1f} dBFS   ·   Input dropouts {worker.dropouts}"
            f"   ·   Output under/overflows: {worker.output_underflows}/{worker.output_overflows}"
            f"   ·   DSP {latest.processing_ms:.2f} ms"
            f"   ·   Output correction "
            f"{max(worker.output_clock_corrections.values(), key=abs, default=0.0):+.0f} ppm"
        )

    def _update_analysis(self, sample_rate: int, show_synchronization: bool) -> None:
        now = time.monotonic()
        future = self._analysis_future
        if future is not None and future.done():
            self._analysis_future = None
            try:
                result, aligned_result = future.result()
            except Exception as exc:
                log_event(
                    logging.ERROR,
                    "live_analysis_failed",
                    "Live graph analysis failed",
                    error_type=type(exc).__name__,
                    reason=str(exc),
                )
            else:
                current_page = self.tabs.currentWidget()
                if current_page is self.synchronization_view:
                    self.synchronization_view.update_snapshot(
                        result, sample_rate, now, aligned_result
                    )
                elif current_page is self.analysis_page:
                    self._render_analysis(result, sample_rate)

        if self._analysis_future is not None or now - self._analysis_submitted_at < 0.5:
            return
        aligned = None
        if show_synchronization and self.worker is not None and self.worker.input_lag_samples != 0:
            aligned = (self.synchronized_history[0].copy(), self.synchronized_history[1].copy())
        primary, reference, output = (self.history[index].copy() for index in range(3))
        self._analysis_future = self._analysis_executor.submit(
            _analyze_snapshots, primary, reference, output, sample_rate, aligned
        )
        self._analysis_submitted_at = now

    def _render_analysis(self, result: AnalysisSnapshot, sample_rate: int) -> None:
        for curve, spectral_db in zip(
            self.spectrum_curves,
            (
                result.primary_spectrum_dbfs,
                result.reference_spectrum_dbfs,
                result.output_spectrum_dbfs,
            ),
            strict=True,
        ):
            curve.setData(result.frequencies_hz, spectral_db)
        self.correlation_curve.setData(
            result.correlation_lags * 1000 / sample_rate, result.correlation
        )
        self.coherence_curve.setData(result.coherence_frequencies_hz, result.coherence)
        self.phase_curve.setData(result.coherence_frequencies_hz, result.phase_radians)
        self.gcc_curve.setData(
            result.gcc_lags * 1000 / sample_rate, result.gcc_correlation
        )
        self.delay_history = np.roll(self.delay_history, -1)
        self.delay_history[-1] = (
            1000 * result.reference_lag_samples / sample_rate
            if result.delay_confidence >= 3
            else np.nan
        )
        self.delay_curve.setData(np.arange(-len(self.delay_history), 0), self.delay_history)
        delay_ms = result.reference_lag_samples * 1000 / sample_rate
        self.analysis_plots[4].setTitle(
            f"GCC-PHAT · {delay_ms:+.2f} ms · confidence {result.delay_confidence:.1f}"
        )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._analysis_executor.shutdown(wait=False, cancel_futures=True)
        if self.worker is not None:
            self.worker.stop()
        log_event(logging.INFO, "application_stopped", "Desktop application stopped")
        super().closeEvent(event)


def main() -> None:
    log_path = configure_logging()
    if log_path is not None:
        log_event(
            logging.INFO,
            "application_started",
            "Desktop application started",
            log_path=str(log_path),
        )
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QtGui.QIcon(str(Path(__file__).parent / "assets" / "app-icon.png")))
    window = MainWindow()
    window.show()
    raise SystemExit(app.exec())
