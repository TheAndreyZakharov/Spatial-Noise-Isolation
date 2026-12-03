"""Bounded file input for clean-voice calibration."""

import math
from pathlib import Path

import soundfile as sf

from .calibration import AcousticProfile, calibrate_voice


def calibrate_recording(
    directory: Path, *, start_s: float = 0, duration_s: float = 10
) -> AcousticProfile:
    """Calibrate from a user-selected clean excerpt, never an unbounded file read."""
    return calibrate_files(
        directory / "primary.wav",
        directory / "reference.wav",
        start_s=start_s,
        duration_s=duration_s,
    )


def calibrate_files(
    primary_path: Path,
    reference_path: Path,
    *,
    start_s: float = 0,
    duration_s: float = 10,
) -> AcousticProfile:
    """Calibrate an explicit mono WAV pair from one bounded interval."""
    if not math.isfinite(start_s) or not math.isfinite(duration_s):
        raise ValueError("Calibration interval must be finite")
    if start_s < 0 or duration_s <= 0 or duration_s > 30:
        raise ValueError("Calibration duration must be in (0, 30] seconds")
    with sf.SoundFile(primary_path) as primary_file:
        with sf.SoundFile(reference_path) as reference_file:
            if primary_file.channels != 1 or reference_file.channels != 1:
                raise ValueError("Calibration requires mono recordings")
            if (
                primary_file.samplerate != reference_file.samplerate
                or primary_file.frames != reference_file.frames
            ):
                raise ValueError("Calibration recordings must have the same rate and length")
            sample_rate = primary_file.samplerate
            start_frame = int(start_s * sample_rate)
            if start_frame >= primary_file.frames:
                raise ValueError("Calibration interval starts after the recording")
            count = min(int(duration_s * sample_rate), primary_file.frames - start_frame)
            if count < 2048:
                raise ValueError("Calibration interval is too short")
            primary_file.seek(start_frame)
            reference_file.seek(start_frame)
            primary = primary_file.read(count, dtype="float64")
            reference = reference_file.read(count, dtype="float64")
    return calibrate_voice(primary, reference, sample_rate)
