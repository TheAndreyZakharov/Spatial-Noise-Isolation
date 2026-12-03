"""Qt worker for nonblocking acoustic-profile creation."""

from pathlib import Path

from PySide6 import QtCore

from .calibration_io import calibrate_recording


class CalibrationSignals(QtCore.QObject):
    completed = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class CalibrationTask(QtCore.QRunnable):
    def __init__(self, directory: Path, start_s: float, duration_s: float, destination: Path):
        super().__init__()
        self.setAutoDelete(False)
        self.directory = directory
        self.start_s = start_s
        self.duration_s = duration_s
        self.destination = destination
        self.signals = CalibrationSignals()

    def run(self) -> None:
        try:
            profile = calibrate_recording(
                self.directory, start_s=self.start_s, duration_s=self.duration_s
            )
            profile.save(self.destination)
        except Exception as exc:
            self.signals.failed.emit(str(exc))
            return
        self.signals.completed.emit((profile, self.destination))
