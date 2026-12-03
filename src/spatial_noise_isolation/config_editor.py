"""Desktop controls for validated DSP settings applied at capture start."""

from PySide6 import QtWidgets

from .config import Mode, SNIConfig


def _integer(minimum: int, maximum: int, value: int) -> QtWidgets.QSpinBox:
    widget = QtWidgets.QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    return widget


def _decimal(
    minimum: float, maximum: float, value: float, *, decimals: int = 4
) -> QtWidgets.QDoubleSpinBox:
    widget = QtWidgets.QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setValue(value)
    return widget


class ConfigEditor(QtWidgets.QWidget):
    """Edit parameters that require an engine rebuild between live sessions."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        defaults = SNIConfig()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 14, 8, 8)
        title = QtWidgets.QLabel("DSP settings")
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(title)
        note = QtWidgets.QLabel(
            "Sample rate, mode, and suppression strength are above the tabs. "
            "Other settings apply the next time capture starts."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        groups = QtWidgets.QHBoxLayout()
        layout.addLayout(groups)
        timing = QtWidgets.QGroupBox("Blocks and transform")
        timing_form = QtWidgets.QFormLayout(timing)
        self.block_size = _integer(16, 8192, defaults.block_size)
        self.fft_size = _integer(32, 16384, defaults.fft_size)
        self.hop_size = _integer(16, 8192, defaults.hop_size)
        self.filter_length = _integer(1, 16384, defaults.filter_length)
        timing_form.addRow("Block size, samples", self.block_size)
        timing_form.addRow("FFT size, samples", self.fft_size)
        timing_form.addRow("STFT hop, samples", self.hop_size)
        timing_form.addRow("Filter length, samples", self.filter_length)
        groups.addWidget(timing)

        adaptation = QtWidgets.QGroupBox("Adaptation and reference")
        adaptation_form = QtWidgets.QFormLayout(adaptation)
        self.adaptation_rate = _decimal(0, 1.9999, defaults.adaptation_rate)
        self.regularization = _decimal(1e-9, 1, defaults.regularization, decimals=9)
        self.leakage = _decimal(0, 0.99999999, defaults.leakage, decimals=8)
        self.reference_gain = _decimal(0, 4, defaults.reference_gain)
        adaptation_form.addRow("Adaptation rate", self.adaptation_rate)
        adaptation_form.addRow("Regularization", self.regularization)
        adaptation_form.addRow("Leakage", self.leakage)
        adaptation_form.addRow("Reference gain", self.reference_gain)
        groups.addWidget(adaptation)

        protection = QtWidgets.QGroupBox("Voice protection")
        protection_form = QtWidgets.QFormLayout(protection)
        self.voice_protection = QtWidgets.QCheckBox("Protect detected speech")
        self.voice_protection.setChecked(defaults.voice_protection)
        self.voice_threshold_db = _decimal(-60, 60, defaults.voice_threshold_db)
        protection_form.addRow(self.voice_protection)
        protection_form.addRow("Relative level threshold, dB", self.voice_threshold_db)
        groups.addWidget(protection)
        layout.addStretch()

    def set_config(self, config: SNIConfig) -> None:
        names = (
            "block_size",
            "fft_size",
            "hop_size",
            "filter_length",
            "adaptation_rate",
            "regularization",
            "leakage",
            "reference_gain",
            "voice_threshold_db",
        )
        for name in names:
            widget = getattr(self, name)
            value = getattr(config, name)
            if value < widget.minimum() or value > widget.maximum():
                raise ValueError(f"{name} is outside the desktop editor range")
            if isinstance(widget, QtWidgets.QDoubleSpinBox) and round(
                value, widget.decimals()
            ) != value:
                raise ValueError(f"{name} needs more precision than the desktop editor supports")
        for name in names:
            getattr(self, name).setValue(getattr(config, name))
        self.voice_protection.setChecked(config.voice_protection)

    def build_config(self, sample_rate: int, mode: Mode, strength: float) -> SNIConfig:
        return SNIConfig(
            sample_rate=sample_rate,
            mode=mode,
            suppression_strength=strength,
            block_size=self.block_size.value(),
            fft_size=self.fft_size.value(),
            hop_size=self.hop_size.value(),
            filter_length=self.filter_length.value(),
            adaptation_rate=self.adaptation_rate.value(),
            regularization=self.regularization.value(),
            leakage=self.leakage.value(),
            reference_gain=self.reference_gain.value(),
            voice_protection=self.voice_protection.isChecked(),
            voice_threshold_db=self.voice_threshold_db.value(),
        )
