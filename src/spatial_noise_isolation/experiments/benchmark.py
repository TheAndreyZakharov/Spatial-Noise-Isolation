"""Comparable offline measurements against an explicitly supplied clean target."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..metrics import si_sdr_db, snr_db
from .offline import process_samples
from .session import SessionReader

BASELINE_MODES = (
    "bypass",
    "manual-subtraction",
    "lms",
    "nlms",
    "leaky-nlms",
    "fdaf",
    "wiener",
    "spectral-subtraction",
)


def _json_metric(value: float) -> float | str:
    return value if math.isfinite(value) else str(value)


def compare_modes(
    primary: np.ndarray,
    reference: np.ndarray,
    clean: np.ndarray,
    sample_rate: int,
    profile: Path | None = None,
) -> dict[str, Any]:
    """Process every selected mode on the same aligned, finite source arrays."""
    arrays = (primary, reference, clean)
    if (
        sample_rate <= 0
        or any(array.ndim != 1 or array.shape != primary.shape for array in arrays)
        or not primary.size
        or any(not np.all(np.isfinite(array)) for array in arrays)
    ):
        raise ValueError("Benchmark requires matching finite nonempty mono signals")
    modes = [*BASELINE_MODES]
    if profile is not None:
        modes.extend(("spatial-reference", "full-sni"))
    results = []
    for mode in modes:
        output = process_samples(
            primary,
            reference,
            sample_rate,
            mode,
            0.8,
            256,
            profile if mode in ("spatial-reference", "full-sni") else None,
        )
        results.append(
            {
                "mode": mode,
                "snr_db": _json_metric(snr_db(output, clean)),
                "si_sdr_db": _json_metric(si_sdr_db(output, clean)),
            }
        )
    return {
        "sample_rate": sample_rate,
        "samples": len(primary),
        "input_snr_db": _json_metric(snr_db(primary, clean)),
        "input_si_sdr_db": _json_metric(si_sdr_db(primary, clean)),
        "results": results,
    }


def compare_session_segment(
    session: Path,
    clean_path: Path,
    start_s: float,
    duration_s: float,
    profile: Path | None = None,
) -> dict[str, Any]:
    """Benchmark a bounded session excerpt and matching clean target excerpt."""
    reader = SessionReader(session)
    segment = reader.read_segment(start_s, duration_s)
    with sf.SoundFile(clean_path) as clean_file:
        if (
            clean_file.channels != 1
            or clean_file.samplerate != reader.sample_rate
            or clean_file.frames != reader.total_frames
        ):
            raise ValueError("Clean target must match the session rate, mono format and length")
        clean_file.seek(segment.start_frame)
        clean = clean_file.read(len(segment.tracks["primary"]), dtype="float32")
    report = compare_modes(
        segment.tracks["primary"],
        segment.tracks["reference"],
        clean,
        reader.sample_rate,
        profile,
    )
    report["session"] = str(session)
    report["clean_target"] = str(clean_path)
    report["start_frame"] = segment.start_frame
    return report
