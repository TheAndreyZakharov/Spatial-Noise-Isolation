"""Bounded conversion of recorded tracks to lossless audio formats."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf

from .session import SessionReader

SUBTYPES = {"PCM_16", "PCM_24", "FLOAT"}


def export_session_audio(
    session: Path,
    output: Path,
    tracks: tuple[str, ...],
    subtype: str = "FLOAT",
) -> dict[str, object]:
    """Export selected synchronized tracks in fixed-size chunks.

    Integer PCM encoding clips values outside [-1, 1]; the count is reported.
    The original Float32 session tracks remain the measurement source.
    """
    reader = SessionReader(session)
    if not tracks or len(set(tracks)) != len(tracks):
        raise ValueError("Choose at least one unique audio track")
    missing = [name for name in tracks if name not in reader.paths]
    if missing:
        raise ValueError(f"Session has no tracks: {', '.join(missing)}")
    extension = output.suffix.lower()
    if extension not in (".wav", ".flac"):
        raise ValueError("Audio export must end in .wav or .flac")
    if subtype not in SUBTYPES or (extension == ".flac" and subtype == "FLOAT"):
        raise ValueError("Choose PCM_16 or PCM_24 for FLAC; WAV also supports FLOAT")
    if extension == ".flac" and len(tracks) > 8:
        raise ValueError("FLAC supports at most eight channels; choose WAV or fewer tracks")
    if output.exists():
        raise FileExistsError(f"Export file already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    clipped_samples = 0
    frames_written = 0
    try:
        with ExitStack() as stack:
            sources = [stack.enter_context(sf.SoundFile(reader.paths[name])) for name in tracks]
            destination = stack.enter_context(
                sf.SoundFile(
                    output,
                    mode="w",
                    samplerate=reader.sample_rate,
                    channels=len(tracks),
                    subtype=subtype,
                    format="FLAC" if extension == ".flac" else "WAV",
                )
            )
            while frames_written < reader.total_frames:
                count = min(8192, reader.total_frames - frames_written)
                data = np.column_stack([source.read(count, dtype="float32") for source in sources])
                if data.shape != (count, len(tracks)) or not np.all(np.isfinite(data)):
                    raise ValueError("Session contains incomplete or non-finite audio")
                if subtype != "FLOAT":
                    clipped_samples += int(np.count_nonzero(np.abs(data) > 1))
                destination.write(data)
                frames_written += count
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return {
        "output": str(output),
        "tracks": list(tracks),
        "sample_rate": reader.sample_rate,
        "frames": frames_written,
        "subtype": subtype,
        "clipped_samples": clipped_samples,
    }
