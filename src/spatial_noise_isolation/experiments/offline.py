"""Shared block processing for CLI, replay and benchmark workflows."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np

from .. import SNIConfig, SNIEngine
from ..calibration import AcousticProfile
from ..config import Mode
from ..switching import TRANSITION_BLOCKS, ModeSwitchProcessor
from ..synchronization import StreamingPairAligner


def process_samples(
    primary: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    mode: str,
    strength: float,
    block_size: int,
    profile: Path | None = None,
    reference_gain: float = 1.0,
) -> np.ndarray:
    engine = SNIEngine(
        SNIConfig(
            sample_rate=sample_rate,
            block_size=block_size,
            mode=cast(Mode, mode),
            suppression_strength=strength,
            reference_gain=reference_gain,
        )
    )
    if profile is not None:
        engine.load_calibration(AcousticProfile.load(profile))
    return stream_engine(primary, reference, engine)


def stream_engine(
    primary: np.ndarray,
    reference: np.ndarray,
    engine: SNIEngine,
    events: dict[int, float] | None = None,
    *,
    align_output: bool = True,
    input_aligner: StreamingPairAligner | None = None,
    input_lag_events: dict[int, float] | None = None,
    on_block: Callable[[SNIEngine, np.ndarray], None] | None = None,
    mode_events: dict[int, Mode] | None = None,
    mode_profile: AcousticProfile | None = None,
    mode_transition_blocks: int = TRANSITION_BLOCKS,
) -> np.ndarray:
    """Process blocks; optionally remove causal latency for an aligned export.

    Replay of a live session must set ``align_output=False`` to retain the
    original live output timeline and compare it with recorded blocks.
    """
    if primary.ndim != 1 or reference.shape != primary.shape or not primary.size:
        raise ValueError("Expected equal nonempty mono audio")
    if mode_events and (align_output or on_block is not None):
        raise ValueError("Mode-changing replay requires causal output without block callbacks")
    processor = (
        ModeSwitchProcessor(engine, mode_profile, mode_transition_blocks)
        if mode_events else None
    )
    block_size = engine.config.block_size
    blocks = []
    for index in range(0, len(primary), block_size):
        if input_lag_events is not None and index in input_lag_events:
            if input_aligner is None:
                raise ValueError("Input lag events require an input aligner")
            input_aligner.set_lag(input_lag_events[index], transition_samples=block_size * 4)
        if processor is not None and mode_events is not None and index in mode_events:
            processor.switch_mode(mode_events[index])
        if events is not None and index in events:
            (processor or engine).set_suppression_strength(events[index])
        left = primary[index : index + block_size]
        right = reference[index : index + block_size]
        if (processor or engine).requires_fixed_block and len(left) < block_size:
            missing = block_size - len(left)
            left = np.pad(left, (0, missing))
            right = np.pad(right, (0, missing))
        if input_aligner is not None:
            left, right = input_aligner.process(left, right)
        block = (processor or engine).process(left, right)
        blocks.append(block)
        if on_block is not None:
            on_block(engine, block)
    if not align_output:
        combined = np.concatenate(blocks)
    elif engine.latency_samples:
        combined = np.concatenate([*blocks, engine.flush()])[engine.latency_samples :]
    else:
        combined = np.concatenate(blocks)
    return combined[: len(primary)]


def process_with_traces(
    primary: np.ndarray, reference: np.ndarray, engine: SNIEngine
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return latency-compensated output and causal diagnostic tracks.

    Diagnostic tracks retain the live output timeline, including startup latency.
    This avoids inventing unavailable tail samples for intermediate DSP stages.
    """
    collected: dict[str, list[np.ndarray]] = {
        "processed_live": [],
        "aligned_primary": [],
        "estimated_noise": [],
        "removed": [],
    }

    def collect(current: SNIEngine, block: np.ndarray) -> None:
        values = {
            "processed_live": block,
            "aligned_primary": current.get_last_aligned_primary(),
            "estimated_noise": current.get_last_estimated_noise(),
            "removed": current.get_last_removed(),
            "processed_reference": current.get_last_processed_reference(),
            "adaptive_output": current.get_last_adaptive_output(),
        }
        for name, value in values.items():
            if value.size:
                if value.shape != block.shape:
                    raise ValueError(f"Diagnostic {name} has an unexpected block length")
                collected.setdefault(name, []).append(value.copy())

    output = stream_engine(primary, reference, engine, on_block=collect)
    tracks = {"primary": primary.copy(), "reference": reference.copy()}
    for name, blocks in collected.items():
        if blocks:
            values = np.concatenate(blocks)[: len(primary)]
            if values.shape != primary.shape:
                raise ValueError(f"Diagnostic {name} does not span the full recording")
            tracks[name] = values
    return output, tracks
