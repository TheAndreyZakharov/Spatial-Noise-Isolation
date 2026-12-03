"""Nonblocking inspection and explicit headphone playback of recorded sessions."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pyqtgraph as pg
import sounddevice as sd
from PySide6 import QtCore, QtWidgets

from .experiments.export_audio import export_session_audio
from .experiments.session import SessionReader, SessionSegment, minmax_envelope


class _LoadSignals(QtCore.QObject):
    loaded = QtCore.Signal(object)
    failed = QtCore.Signal(object)


class _LoadTask(QtCore.QRunnable):
    def __init__(self, directory: Path, start_s: float, duration_s: float, generation: int):
        super().__init__()
        self.setAutoDelete(False)
        self.directory = directory
        self.start_s = start_s
        self.duration_s = duration_s
        self.generation = generation
        self.signals = _LoadSignals()

    def run(self) -> None:
        try:
            reader = SessionReader(self.directory)
            segment = reader.read_segment(self.start_s, self.duration_s)
            self.signals.loaded.emit((self.generation, reader, segment))
        except Exception as exc:
            self.signals.failed.emit((self.generation, str(exc)))


class _ExportSignals(QtCore.QObject):
    completed = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class _ExportTask(QtCore.QRunnable):
    def __init__(self, directory: Path, output: Path, tracks: tuple[str, ...], subtype: str):
        super().__init__()
        self.setAutoDelete(False)
        self.directory = directory
        self.output = output
        self.tracks = tracks
        self.subtype = subtype
        self.signals = _ExportSignals()

    def run(self) -> None:
        try:
            self.signals.completed.emit(
                export_session_audio(self.directory, self.output, self.tracks, self.subtype)
            )
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class SessionViewer(QtWidgets.QWidget):
    """Show bounded waveform excerpts while file I/O runs in a worker thread."""

    def __init__(self, output_device: Callable[[], int | None], parent=None) -> None:
        super().__init__(parent)
        self.output_device = output_device
        self.directory: Path | None = None
        self.reader: SessionReader | None = None
        self.segment: SessionSegment | None = None
        self._generation = 0
        self._tasks: dict[int, _LoadTask] = {}
        self._export_task: _ExportTask | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)

        controls = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("Open session")
        self.open_button.clicked.connect(self._choose_directory)
        self.path_label = QtWidgets.QLabel("No session selected")
        self.path_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        controls.addWidget(self.open_button)
        controls.addWidget(self.path_label, stretch=1)
        controls.addWidget(QtWidgets.QLabel("Start"))
        self.start_time = QtWidgets.QDoubleSpinBox()
        self.start_time.setRange(0, 1_000_000)
        self.start_time.setSuffix(" s")
        controls.addWidget(self.start_time)
        controls.addWidget(QtWidgets.QLabel("Duration"))
        self.duration = QtWidgets.QDoubleSpinBox()
        self.duration.setRange(0.1, 10)
        self.duration.setValue(3)
        self.duration.setSuffix(" s")
        controls.addWidget(self.duration)
        self.reload_button = QtWidgets.QPushButton("Load excerpt")
        self.reload_button.clicked.connect(self.reload)
        controls.addWidget(self.reload_button)
        layout.addLayout(controls)

        playback = QtWidgets.QHBoxLayout()
        playback.addWidget(QtWidgets.QLabel("Listen through selected headphones"))
        self.play_source = QtWidgets.QComboBox()
        for name, label in (
            ("primary", "K688 input"),
            ("reference", "K670 input"),
            ("aligned_primary", "Aligned input"),
            ("estimated_noise", "Estimated noise"),
            ("processed_reference", "Reference after voice reduction"),
            ("adaptive_output", "Adaptive stage output"),
            ("synchronized_primary", "Aligned K688"),
            ("synchronized_reference", "Aligned K670"),
            ("processed", "Processed output"),
            ("removed", "Removed signal"),
        ):
            self.play_source.addItem(label, name)
        playback.addWidget(self.play_source)
        self.play_button = QtWidgets.QPushButton("Play")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.play)
        playback.addWidget(self.play_button)
        stop = QtWidgets.QPushButton("Stop playback")
        stop.clicked.connect(sd.stop)
        playback.addWidget(stop)
        playback.addStretch()
        layout.addLayout(playback)

        export_controls = QtWidgets.QHBoxLayout()
        export_controls.addWidget(QtWidgets.QLabel("Export recording"))
        self.export_tracks = QtWidgets.QComboBox()
        self.export_tracks.addItem("Processed output", ("processed",))
        self.export_tracks.addItem("K688 input", ("primary",))
        self.export_tracks.addItem("K670 input", ("reference",))
        self.export_tracks.addItem("Both microphones · 2 channels", ("primary", "reference"))
        self.export_tracks.addItem("All available tracks", "all")
        export_controls.addWidget(self.export_tracks)
        self.export_format = QtWidgets.QComboBox()
        for label, suffix, subtype in (
            ("WAV Float32", ".wav", "FLOAT"),
            ("WAV PCM 16", ".wav", "PCM_16"),
            ("WAV PCM 24", ".wav", "PCM_24"),
            ("FLAC PCM 16", ".flac", "PCM_16"),
            ("FLAC PCM 24", ".flac", "PCM_24"),
        ):
            self.export_format.addItem(label, (suffix, subtype))
        export_controls.addWidget(self.export_format)
        self.export_button = QtWidgets.QPushButton("Export audio…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        export_controls.addWidget(self.export_button)
        export_controls.addStretch()
        layout.addLayout(export_controls)

        self.status = QtWidgets.QLabel("Choose a recorded session folder")
        layout.addWidget(self.status)
        waveform_tabs = QtWidgets.QTabWidget()
        main_waves = QtWidgets.QWidget()
        main_grid = QtWidgets.QGridLayout(main_waves)
        intermediate_waves = QtWidgets.QWidget()
        intermediate_grid = QtWidgets.QGridLayout(intermediate_waves)
        synchronization_waves = QtWidgets.QWidget()
        synchronization_grid = QtWidgets.QGridLayout(synchronization_waves)
        waveform_tabs.addTab(main_waves, "Main signals")
        waveform_tabs.addTab(intermediate_waves, "Intermediate signals")
        waveform_tabs.addTab(synchronization_waves, "Input alignment")
        self.plots: dict[str, pg.PlotWidget] = {}
        self.curves: dict[str, pg.PlotDataItem] = {}
        for grid, definitions in (
            (
                main_grid,
                (
                    ("primary", "K688 input", "#50d5e8"),
                    ("reference", "K670 input", "#e86aae"),
                    ("processed", "Processed output", "#e8bb61"),
                    ("removed", "Removed signal", "#a886f4"),
                ),
            ),
            (
                intermediate_grid,
                (
                    ("estimated_noise", "Estimated noise", "#8bcb81"),
                    ("processed_reference", "Reference after voice reduction", "#ec8b98"),
                    ("adaptive_output", "After adaptive filter", "#b7a0f4"),
                ),
            ),
            (
                synchronization_grid,
                (
                    ("synchronized_primary", "Aligned K688", "#50d5e8"),
                    ("synchronized_reference", "Aligned K670", "#e86aae"),
                ),
            ),
        ):
            for index, (name, label, color) in enumerate(definitions):
                plot = pg.PlotWidget(title=label)
                plot.setLabel("left", "Amplitude", units="FS")
                plot.setLabel("bottom", "Recording time", units="s")
                plot.setYRange(-1, 1)
                plot.showGrid(x=True, y=True, alpha=0.15)
                self.plots[name] = plot
                self.curves[name] = plot.plot(pen=pg.mkPen(color, width=1.3))
                grid.addWidget(plot, index // 2, index % 2)
        layout.addWidget(waveform_tabs, stretch=3)
        self.metadata_view = QtWidgets.QTextBrowser()
        self.metadata_view.setPlaceholderText("Metadata appears after opening a session")
        self.metrics_view = QtWidgets.QTextBrowser()
        self.metrics_view.setPlaceholderText("Metrics appear after opening a session")
        details = QtWidgets.QTabWidget()
        details.addTab(self.metadata_view, "Metadata")
        details.addTab(self.metrics_view, "Digital levels")
        self.events_table = QtWidgets.QTableWidget(0, 4)
        self.events_table.setHorizontalHeaderLabels(
            ("Time, s", "Event", "Value", "Details")
        )
        self.events_table.horizontalHeader().setStretchLastSection(True)
        self.events_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        details.addTab(self.events_table, "Events")
        layout.addWidget(details, stretch=1)

    def _choose_directory(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Open recorded session", str(Path.home())
        )
        if selected:
            self.open_session(Path(selected))

    def open_session(self, directory: Path) -> None:
        self.directory = directory
        self.path_label.setText(str(directory))
        self.start_time.setValue(0)
        self.reload()

    def reload(self) -> None:
        if self.directory is None:
            self.status.setText("Choose a session folder first")
            return
        self._generation += 1
        self.reader = None
        self.segment = None
        self.events_table.setRowCount(0)
        self.play_button.setEnabled(False)
        self.export_button.setEnabled(False)
        task = _LoadTask(
            self.directory, self.start_time.value(), self.duration.value(), self._generation
        )
        task.signals.loaded.connect(self._on_loaded)
        task.signals.failed.connect(self._on_failed)
        self._tasks[self._generation] = task
        self.status.setText("Loading excerpt…")
        QtCore.QThreadPool.globalInstance().start(task)

    def _on_loaded(self, payload: object) -> None:
        generation, reader, segment = cast(tuple[int, SessionReader, SessionSegment], payload)
        self._tasks.pop(generation, None)
        if generation != self._generation:
            return
        self.reader = reader
        self.segment = segment
        self.play_button.setEnabled(True)
        self.export_button.setEnabled(True)
        self.start_time.setMaximum(max(0, reader.duration_s - 1 / reader.sample_rate))
        excerpt_start_s = segment.start_frame / reader.sample_rate
        self.status.setText(
            f"{reader.sample_rate:,} Hz · {reader.duration_s:.2f} s · "
            f"tracks: {len(segment.tracks)} · excerpt at {excerpt_start_s:.2f} s"
        )
        self.metadata_view.setPlainText(json.dumps(reader.metadata, ensure_ascii=False, indent=2))
        self.metrics_view.setPlainText(json.dumps(reader.metrics, ensure_ascii=False, indent=2))
        self._show_events(reader.metadata, reader.sample_rate)
        for name, curve in self.curves.items():
            samples = segment.tracks.get(name)
            if samples is None:
                curve.setData([], [])
                continue
            times, values = minmax_envelope(
                samples, segment.start_frame, segment.sample_rate, max_points=2500
            )
            curve.setData(times, values)
            self.plots[name].setXRange(times[0], times[-1], padding=0.02)

    def _on_failed(self, payload: object) -> None:
        generation, message = cast(tuple[int, str], payload)
        self._tasks.pop(generation, None)
        if generation == self._generation:
            self.reader = None
            self.segment = None
            self.play_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.status.setText(f"Could not open session: {message}")

    def _show_events(self, metadata: dict[str, object], sample_rate: int) -> None:
        rows: list[tuple[int, str, str, str]] = []
        initial_mode = metadata.get("mode")
        if isinstance(initial_mode, str):
            latency = metadata.get("latency_samples")
            rows.append((
                0, "Initial mode", initial_mode,
                f"Latency: {latency} samples" if isinstance(latency, int) else "",
            ))
        for key, label, value_key in (
            ("mode_events", "Mode", "mode"),
            ("parameter_events", "Suppression strength", "suppression_strength"),
            ("input_lag_events", "Input offset", "input_lag_samples"),
        ):
            events = metadata.get(key)
            if not isinstance(events, list):
                continue
            for event in events:
                if not isinstance(event, dict):
                    continue
                index = event.get("sample_index")
                value = event.get(value_key)
                if type(index) is not int or index < 0 or value is None:
                    continue
                detail = ""
                if key == "mode_events" and type(event.get("latency_samples")) is int:
                    detail = f"Latency: {event['latency_samples']} samples"
                elif key == "input_lag_events":
                    detail = "Positive offset delays the primary channel"
                rows.append((index, label, str(value), detail))
        rows.sort(key=lambda row: row[0])
        self.events_table.setRowCount(len(rows))
        for row_index, (sample_index, label, value, detail) in enumerate(rows):
            for column, text_value in enumerate((
                f"{sample_index / sample_rate:.3f}", label, value, detail
            )):
                self.events_table.setItem(
                    row_index, column, QtWidgets.QTableWidgetItem(text_value)
                )

    def export(self) -> None:
        if self.reader is None or self.directory is None or self._export_task is not None:
            return
        selection = self.export_tracks.currentData()
        tracks = tuple(self.reader.paths) if selection == "all" else tuple(selection)
        absent = [name for name in tracks if name not in self.reader.paths]
        if absent:
            self.status.setText(f"Session is missing tracks: {', '.join(absent)}")
            return
        suffix, subtype = self.export_format.currentData()
        name = "session" if len(tracks) > 1 else tracks[0]
        selected, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export audio",
            str(self.directory.parent / f"{self.directory.name}-{name}{suffix}"),
            f"Audio (*{suffix})",
        )
        if not selected:
            return
        output = Path(selected)
        if output.suffix.lower() != suffix:
            self.status.setText(f"This format requires a {suffix} file")
            return
        task = _ExportTask(self.directory, output, tracks, subtype)
        task.signals.completed.connect(self._on_exported)
        task.signals.failed.connect(self._on_export_failed)
        self._export_task = task
        self.export_button.setEnabled(False)
        self.status.setText("Exporting audio…")
        QtCore.QThreadPool.globalInstance().start(task)

    def _on_exported(self, result: object) -> None:
        self._export_task = None
        self.export_button.setEnabled(self.reader is not None)
        details = cast(dict[str, object], result)
        self.status.setText(
            f"Exported: {details['output']} · {details['frames']} samples · "
            f"outside ±1: {details['clipped_samples']}"
        )

    def _on_export_failed(self, message: str) -> None:
        self._export_task = None
        self.export_button.setEnabled(self.reader is not None)
        self.status.setText(f"Export failed: {message}")

    def play(self) -> None:
        segment = self.segment
        device = self.output_device()
        if segment is None:
            self.status.setText("Load a recording excerpt first")
            return
        if device is None:
            self.status.setText("Select headphones and stop live capture first")
            return
        name = self.play_source.currentData()
        samples = segment.tracks.get(name)
        if samples is None:
            self.status.setText(f"Session has no {name} track")
            return
        try:
            sd.stop()
            sd.play(samples, segment.sample_rate, device=device, blocking=False)
        except (sd.PortAudioError, ValueError) as exc:
            self.status.setText(f"Playback failed: {exc}")
            return
        self.status.setText(f"Playing: {self.play_source.currentText()}")
