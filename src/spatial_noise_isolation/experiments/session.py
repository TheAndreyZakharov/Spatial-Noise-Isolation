"""Read bounded excerpts of a recorded experiment without loading the whole session."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

TRACKS = (
    "primary",
    "reference",
    "aligned_primary",
    "estimated_noise",
    "processed",
    "removed",
    "processed_reference",
    "adaptive_output",
    "synchronized_primary",
    "synchronized_reference",
)
REQUIRED_TRACKS = ("primary", "reference", "processed")


@dataclass(frozen=True, slots=True)
class SessionSegment:
    sample_rate: int
    start_frame: int
    total_frames: int
    tracks: dict[str, NDArray[np.float32]]


class SessionReader:
    """Validate a session once, then seek to short excerpts on demand."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.paths = {name: directory / f"{name}.wav" for name in TRACKS}
        missing = [name for name in REQUIRED_TRACKS if not self.paths[name].is_file()]
        if missing:
            raise ValueError(f"Session is missing audio tracks: {', '.join(missing)}")
        self.paths = {name: path for name, path in self.paths.items() if path.is_file()}
        details = {name: sf.info(path) for name, path in self.paths.items()}
        first = details["primary"]
        if first.channels != 1 or first.frames == 0:
            raise ValueError("Session tracks must contain mono audio")
        for name, info in details.items():
            if (
                info.channels != 1
                or info.samplerate != first.samplerate
                or info.frames != first.frames
            ):
                raise ValueError(f"Track {name} has a different channel count, rate or length")
        self.sample_rate = first.samplerate
        self.total_frames = first.frames
        metadata_path = directory / "metadata.json"
        self.metadata: dict[str, Any] = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        )
        if not isinstance(self.metadata, dict):
            raise ValueError("Session metadata must be a JSON object")
        metrics_path = directory / "metrics.json"
        self.metrics: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        )
        if not isinstance(self.metrics, dict):
            raise ValueError("Session metrics must be a JSON object")

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.sample_rate

    def read_segment(self, start_s: float, duration_s: float) -> SessionSegment:
        if not math.isfinite(start_s) or not math.isfinite(duration_s):
            raise ValueError("Segment times must be finite")
        if start_s < 0 or duration_s <= 0 or duration_s > 10:
            raise ValueError("Choose a nonnegative start and a duration up to 10 seconds")
        start_frame = int(start_s * self.sample_rate)
        if start_frame >= self.total_frames:
            raise ValueError("Segment starts after the end of the recording")
        count = min(max(1, int(duration_s * self.sample_rate)), self.total_frames - start_frame)
        tracks = {}
        for name, path in self.paths.items():
            with sf.SoundFile(path) as file:
                file.seek(start_frame)
                samples = file.read(count, dtype="float32")
            if samples.shape != (count,) or not np.all(np.isfinite(samples)):
                raise ValueError(f"Track {name} contains invalid audio")
            tracks[name] = samples
        return SessionSegment(self.sample_rate, start_frame, self.total_frames, tracks)


def minmax_envelope(
    samples: NDArray[np.float32], start_frame: int, sample_rate: int, max_points: int = 2000
) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
    """Downsample a waveform while preserving peaks inside each display bin."""
    if samples.ndim != 1 or sample_rate <= 0 or max_points < 2:
        raise ValueError("Invalid waveform display settings")
    if samples.size <= max_points:
        return (start_frame + np.arange(samples.size)) / sample_rate, samples.copy()
    stride = int(math.ceil(samples.size / (max_points // 2)))
    starts = np.arange(0, samples.size, stride)
    ends = np.minimum(starts + stride, samples.size)
    lows = np.minimum.reduceat(samples, starts)
    highs = np.maximum.reduceat(samples, starts)
    times = (start_frame + (starts + ends - 1) / 2) / sample_rate
    values = np.empty(2 * len(starts), dtype=np.float32)
    values[::2] = lows
    values[1::2] = highs
    return np.repeat(times, 2), values
