"""Headphone source selection with a short click-free transition."""

from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

MonitorSource = Literal[
    "primary", "reference", "aligned_primary", "estimated_noise", "processed", "removed"
]
SOURCES: tuple[MonitorSource, ...] = (
    "primary",
    "reference",
    "aligned_primary",
    "estimated_noise",
    "processed",
    "removed",
)


class MonitorFrame(Protocol):
    primary: NDArray[np.float32]
    reference: NDArray[np.float32]
    aligned_primary: NDArray[np.float32]
    estimated_noise: NDArray[np.float32]
    output: NDArray[np.float32]
    removed: NDArray[np.float32]


class MonitorRouter:
    """Choose a diagnostic track; transition during one block on source changes."""

    def __init__(self, source: MonitorSource = "processed") -> None:
        if source not in SOURCES:
            raise ValueError(f"Unknown monitor source: {source}")
        self.source = source
        self._previous = source
        self.level_matching = False
        self._processed_gain = 1.0

    def select(self, source: MonitorSource) -> None:
        if source not in SOURCES:
            raise ValueError(f"Unknown monitor source: {source}")
        self.source = source

    def set_level_matching(self, enabled: bool) -> None:
        self.level_matching = bool(enabled)

    def process(self, frame: MonitorFrame) -> NDArray[np.float32]:
        if self.level_matching:
            reference_rms = float(np.sqrt(np.mean(frame.aligned_primary.astype(np.float64) ** 2)))
            output_rms = float(np.sqrt(np.mean(frame.output.astype(np.float64) ** 2)))
            if reference_rms > 1e-4 and output_rms > 1e-4:
                target = float(np.clip(reference_rms / output_rms, 0.5, 2.0))
                self._processed_gain += 0.1 * (target - self._processed_gain)
        else:
            self._processed_gain += 0.1 * (1.0 - self._processed_gain)
        selected = self.source
        current = self._track(frame, selected, self._processed_gain)
        if selected == self._previous:
            return np.clip(current, -1, 1).astype(np.float32)
        old = self._track(frame, self._previous, self._processed_gain)
        mix = np.linspace(0, 1, len(current), dtype=np.float32)
        self._previous = selected
        return np.clip(old * (1 - mix) + current * mix, -1, 1).astype(np.float32)

    @staticmethod
    def _track(
        frame: MonitorFrame, source: MonitorSource, processed_gain: float
    ) -> NDArray[np.float32]:
        if source == "processed":
            return frame.output * processed_gain
        return getattr(frame, source)
