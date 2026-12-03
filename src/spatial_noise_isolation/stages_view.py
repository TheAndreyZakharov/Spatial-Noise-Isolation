"""Live plots of intermediate DSP signals, separate from the input monitor."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .audio.live import Frame


class StagesView(QtWidgets.QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.wave_history = np.zeros((5, 4096), dtype=np.float32)
        self.spectra = np.full((2, 256, 160), -100, dtype=np.float32)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        self.status = QtWidgets.QLabel("Waiting for signal")
        self.status.setStyleSheet("font-size: 16px; padding: 6px;")
        layout.addWidget(self.status)
        self.plot_tabs = QtWidgets.QTabWidget()
        wave_page = QtWidgets.QWidget()
        wave_layout = QtWidgets.QVBoxLayout(wave_page)
        spectral_page = QtWidgets.QWidget()
        spectral_layout = QtWidgets.QVBoxLayout(spectral_page)
        self.plot_tabs.addTab(wave_page, "Stage waveforms")
        self.plot_tabs.addTab(spectral_page, "Spectrograms")
        grid = QtWidgets.QGridLayout()
        self.wave_curves = []
        for index, (name, color) in enumerate(
            (
                ("Primary input aligned to output", "#50d5e8"),
                ("Reference after voice leakage reduction", "#e86aae"),
                ("Estimated noise", "#a886f4"),
                ("After adaptive filter", "#8bcb81"),
                ("Processed output", "#e8bb61"),
            )
        ):
            plot = pg.PlotWidget(title=name)
            plot.setLabel("bottom", "Time", units="s")
            plot.setLabel("left", "Amplitude", units="FS")
            plot.setYRange(-1, 1)
            plot.setXRange(0, 0.1, padding=0)
            plot.showGrid(x=True, y=True, alpha=0.15)
            curve = plot.plot(pen=pg.mkPen(color, width=1.4))
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
            self.wave_curves.append(curve)
            if index == 4:
                grid.addWidget(plot, 2, 0, 1, 2)
            else:
                grid.addWidget(plot, index // 2, index % 2)
        wave_layout.addLayout(grid, stretch=1)
        heatmap_row = QtWidgets.QHBoxLayout()
        colors = pg.ColorMap(
            [0.0, 0.25, 0.55, 0.8, 1.0],
            ["#110e25", "#522474", "#a34293", "#e15a69", "#ffcb82"],
        )
        self.heatmap_images = []
        self.heatmap_plots = []
        for index, name in enumerate(("Processed reference spectrogram", "Noise spectrogram")):
            plot = pg.PlotWidget(title=name)
            plot.setLabel("left", "Frequency", units="Hz")
            plot.setLabel("bottom", "History", units="frames")
            image = pg.ImageItem(axisOrder="row-major")
            image.setColorMap(colors)
            image.setImage(self.spectra[index], autoLevels=False, levels=(-90, 35))
            plot.addItem(image)
            plot.setXRange(-160, 0, padding=0)
            self.heatmap_images.append(image)
            self.heatmap_plots.append(plot)
            heatmap_row.addWidget(plot)
        spectral_layout.addLayout(heatmap_row, stretch=1)
        layout.addWidget(self.plot_tabs, stretch=1)
        note = QtWidgets.QLabel(
            "Processed reference and adaptive output are available in spatial modes only. "
            "Noise estimates depend on the selected algorithm."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

    def reset(self, sample_rate: int) -> None:
        self.wave_history.fill(0)
        self.spectra.fill(-100)
        self.status.setText("Waiting for signal")
        for curve in self.wave_curves:
            curve.setData([], [])
        for image, plot in zip(self.heatmap_images, self.heatmap_plots, strict=True):
            image.setImage(self.spectra[0], autoLevels=False, levels=(-90, 35))
            image.setRect(QtCore.QRectF(-160, 0, 160, sample_rate / 2))
            plot.setYRange(0, sample_rate / 2, padding=0)

    def ingest(self, frame: Frame, update_spectra: bool = False) -> None:
        signals = (
            frame.aligned_primary,
            frame.processed_reference,
            frame.estimated_noise,
            frame.adaptive_output,
            frame.output,
        )
        for index, samples in enumerate(signals):
            if samples.size:
                length = min(samples.size, self.wave_history.shape[1])
                self.wave_history[index] = np.roll(self.wave_history[index], -length)
                self.wave_history[index, -length:] = samples[-length:]
            elif index in (1, 3):
                self.wave_history[index].fill(0)
        if update_spectra:
            for index, samples in enumerate((frame.processed_reference, frame.estimated_noise)):
                if samples.size:
                    spectrum = np.fft.rfft(samples * np.hanning(len(samples)), n=512)
                    magnitude = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-5))
                    self.spectra[index] = np.roll(self.spectra[index], -1, axis=1)
                    self.spectra[index, :, -1] = magnitude[1:257]
                elif index == 0:
                    self.spectra[index].fill(-100)
        self.status.setText(
            "Intermediate signals · "
            + (
                "processed reference active"
                if frame.processed_reference.size
                else "processed reference unavailable"
            )
        )

    def refresh(self, sample_rate: int) -> None:
        if self.plot_tabs.currentWidget() is self.plot_tabs.widget(0):
            x = np.arange(self.wave_history.shape[1]) / sample_rate
            for curve, samples in zip(self.wave_curves, self.wave_history, strict=True):
                curve.setData(x, samples)
        else:
            for image, values in zip(self.heatmap_images, self.spectra, strict=True):
                image.setImage(values, autoLevels=False, levels=(-90, 35))
