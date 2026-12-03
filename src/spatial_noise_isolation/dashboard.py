"""Readable live digital-level and audio-health dashboard."""

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from .audio.live import AudioWorker, Frame


class LiveDashboard(QtWidgets.QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        heading = QtWidgets.QLabel("Digital levels and stream status")
        heading.setStyleSheet("font-size: 20px; font-weight: 600; padding: 4px;")
        layout.addWidget(heading)
        cards = QtWidgets.QHBoxLayout()
        self.rms_bars: list[QtWidgets.QProgressBar] = []
        self.peak_bars: list[QtWidgets.QProgressBar] = []
        self.clip_labels: list[QtWidgets.QLabel] = []
        for title, color in (
            ("K688 input", "#50d5e8"),
            ("K670 input", "#e86aae"),
            ("Processed output", "#e8bb61"),
        ):
            card = QtWidgets.QGroupBox(title)
            card.setStyleSheet(
                "QGroupBox { border: 1px solid #3a435f; border-radius: 8px; margin-top: 12px;"
                "padding: 14px; font-size: 16px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }"
            )
            column = QtWidgets.QVBoxLayout(card)
            for caption, bars in (("RMS, dBFS", self.rms_bars), ("Peak, dBFS", self.peak_bars)):
                column.addWidget(QtWidgets.QLabel(caption))
                bar = QtWidgets.QProgressBar()
                bar.setRange(0, 90)
                bar.setValue(0)
                bar.setFormat("—")
                bar.setStyleSheet(
                    "QProgressBar { background: #22283a; border: 1px solid #3a435f;"
                    "border-radius: 5px; height: 26px; text-align: center; }"
                    f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}"
                )
                column.addWidget(bar)
                bars.append(bar)
            clipped = QtWidgets.QLabel("Clipping: no")
            column.addWidget(clipped)
            self.clip_labels.append(clipped)
            cards.addWidget(card)
        layout.addLayout(cards)
        self.level_history = np.full((3, 180), np.nan, dtype=np.float32)
        self.level_plot = pg.PlotWidget(title="RMS history · recent blocks")
        self.level_plot.setLabel("left", "Level", units="dBFS")
        self.level_plot.setLabel("bottom", "Display updates")
        self.level_plot.setYRange(-90, 3)
        self.level_plot.setXRange(-179, 0, padding=0)
        self.level_plot.showGrid(x=True, y=True, alpha=0.2)
        self.level_curves = [
            self.level_plot.plot(pen=pg.mkPen(color, width=2))
            for color in ("#50d5e8", "#e86aae", "#e8bb61")
        ]
        layout.addWidget(self.level_plot, stretch=1)
        self.signal_status = QtWidgets.QLabel("Voice and noise estimate: waiting")
        self.signal_status.setStyleSheet("font-size: 15px; padding: 8px;")
        layout.addWidget(self.signal_status)
        self.stream_status = QtWidgets.QLabel("Waiting for capture")
        self.stream_status.setStyleSheet("font-size: 15px; padding: 12px;")
        self.stream_status.setWordWrap(True)
        layout.addWidget(self.stream_status)
        note = QtWidgets.QLabel(
            "Levels use dBFS, a digital scale. Without acoustic calibration they do not "
            "measure sound pressure level (dB SPL)."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

    def update_frame(self, frame: Frame, worker: AudioWorker) -> None:
        for index, (rms, peak) in enumerate(
            (
                (frame.primary_dbfs, frame.primary_peak_dbfs),
                (frame.reference_dbfs, frame.reference_peak_dbfs),
                (frame.output_dbfs, frame.output_peak_dbfs),
            )
        ):
            for value, bar in ((rms, self.rms_bars[index]), (peak, self.peak_bars[index])):
                bar.setValue(max(0, min(90, round(value + 90))) if math.isfinite(value) else 0)
                bar.setFormat(f"{value:.1f} dBFS" if math.isfinite(value) else "silence")
            clipped = peak >= -0.01
            self.clip_labels[index].setText("Clipping: YES" if clipped else "Clipping: no")
            self.clip_labels[index].setStyleSheet("color: #ff7777;" if clipped else "")
            self.level_history[index, :-1] = self.level_history[index, 1:]
            self.level_history[index, -1] = rms if math.isfinite(rms) else np.nan
            self.level_curves[index].setData(
                np.arange(-self.level_history.shape[1] + 1, 1),
                self.level_history[index],
            )
        estimate = frame.estimated_noise_dbfs
        noise_text = f"{estimate:.1f} dBFS" if math.isfinite(estimate) else "silence"
        self.signal_status.setText(
            f"Speech activity (heuristic): {frame.speech_confidence:.2f} · "
            f"Estimated noise: {noise_text}"
        )
        max_correction = max(worker.output_clock_corrections.values(), key=abs, default=0.0)
        self.stream_status.setText(
            f"{worker.config.sample_rate:,} Hz · block {worker.config.block_size} samples · "
            f"DSP {frame.processing_ms:.2f} ms · input dropouts {worker.dropouts} · "
            f"output under/overflows {worker.output_underflows}/{worker.output_overflows} · "
            f"output correction {max_correction:+.0f} ppm"
        )
