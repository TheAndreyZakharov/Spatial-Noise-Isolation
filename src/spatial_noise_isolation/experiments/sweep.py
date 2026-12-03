"""Reproducible comparison and numeric sweeps of full DSP configurations."""

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .. import SNIConfig, SNIEngine
from ..calibration import AcousticProfile
from ..metrics import si_sdr_db, snr_db
from .offline import stream_engine
from .session import SessionReader

SWEEP_PARAMETERS = (
    "suppression_strength",
    "adaptation_rate",
    "filter_length",
    "reference_gain",
    "regularization",
    "leakage",
    "voice_threshold_db",
    "fft_size",
    "hop_size",
    "block_size",
)
INTEGER_PARAMETERS = {"filter_length", "fft_size", "hop_size", "block_size"}


def expand_variants(
    named_configs: list[tuple[str, SNIConfig]],
    parameter: str | None = None,
    values: list[float] | None = None,
) -> list[tuple[str, SNIConfig]]:
    """Validate and expand one-dimensional sweeps without silently changing other fields."""
    if not named_configs or len({name for name, _ in named_configs}) != len(named_configs):
        raise ValueError("Choose at least one uniquely named configuration")
    if (parameter is None) != (values is None):
        raise ValueError("Parameter and values must be supplied together")
    if parameter is None:
        return named_configs.copy()
    if parameter not in SWEEP_PARAMETERS or not values:
        raise ValueError("Unsupported sweep parameter or empty values")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Sweep values must be finite")
    if len(set(values)) != len(values):
        raise ValueError("Sweep values must be unique")
    variants = []
    for name, config in named_configs:
        for value in values:
            if parameter in INTEGER_PARAMETERS:
                if not float(value).is_integer():
                    raise ValueError(f"{parameter} requires integer sweep values")
                new_value: int | float = int(value)
            else:
                new_value = value
            try:
                updated = config.updated(**{parameter: new_value})
            except ValueError as exc:
                raise ValueError(f"Invalid {name} with {parameter}={value:g}: {exc}") from exc
            variants.append((f"{name} · {parameter}={value:g}", updated))
    return variants


def compare_configurations(
    primary: np.ndarray,
    reference: np.ndarray,
    clean: np.ndarray,
    sample_rate: int,
    variants: list[tuple[str, SNIConfig]],
    profile: AcousticProfile | None = None,
) -> dict[str, Any]:
    """Process each configuration from reset state on identical aligned source data."""
    arrays = (primary, reference, clean)
    if (
        sample_rate <= 0
        or not variants
        or any(item.ndim != 1 or item.shape != primary.shape for item in arrays)
        or not primary.size
        or any(not np.all(np.isfinite(item)) for item in arrays)
    ):
        raise ValueError("Sweep needs equal finite nonempty mono signals")
    if len({name for name, _ in variants}) != len(variants):
        raise ValueError("Variant names must be unique")
    input_snr = snr_db(primary, clean)
    input_si_sdr = si_sdr_db(primary, clean)
    results = []
    for name, config in variants:
        if config.sample_rate != sample_rate:
            raise ValueError(f"{name}: configuration sample rate does not match audio")
        if config.mode in ("spatial-reference", "full-sni") and profile is None:
            raise ValueError(f"{name}: spatial mode requires a voice profile")
        engine = SNIEngine(config)
        if profile is not None and config.mode in ("spatial-reference", "full-sni"):
            engine.load_calibration(profile)
        output = stream_engine(primary, reference, engine)
        snr = snr_db(output, clean)
        si_sdr = si_sdr_db(output, clean)
        metrics = engine.get_metrics()
        results.append(
            {
                "mode": name,
                "processing_mode": config.mode,
                "configuration": asdict(config),
                "snr_db": snr if math.isfinite(snr) else str(snr),
                "si_sdr_db": si_sdr if math.isfinite(si_sdr) else str(si_sdr),
                "snr_improvement_db": (
                    snr - input_snr if math.isfinite(snr - input_snr) else str(snr - input_snr)
                ),
                "processing_ms_p95": metrics["processing_ms_p95"],
                "real_time_factor": metrics["real_time_factor"],
            }
        )
    return {
        "sample_rate": sample_rate,
        "samples": int(primary.size),
        "input_snr_db": input_snr if math.isfinite(input_snr) else str(input_snr),
        "input_si_sdr_db": (
            input_si_sdr if math.isfinite(input_si_sdr) else str(input_si_sdr)
        ),
        "results": results,
    }


def load_session_target(
    session: Path, clean_path: Path, start_s: float, duration_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Read only one bounded, time-aligned excerpt from a recorded session."""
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
    return (
        segment.tracks["primary"],
        segment.tracks["reference"],
        clean,
        reader.sample_rate,
        segment.start_frame,
    )
