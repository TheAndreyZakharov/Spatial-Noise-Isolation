"""Measure synthetic per-block DSP timing without claiming hardware validation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spatial_noise_isolation import SNIConfig, SNIEngine
from spatial_noise_isolation.calibration import calibrate_voice
from spatial_noise_isolation.config import Mode
from spatial_noise_isolation.synchronization import StreamingPairAligner
from spatial_noise_isolation.system_info import system_report

MODES: tuple[Mode, ...] = (
    "bypass",
    "manual-subtraction",
    "lms",
    "nlms",
    "leaky-nlms",
    "fdaf",
    "wiener",
    "spectral-subtraction",
    "spatial-reference",
    "full-sni",
)


def run(blocks: int, warmup: int, sample_rate: int = 48_000, block_size: int = 256) -> dict:
    if blocks < 10 or warmup < 0:
        raise ValueError("Use at least ten measured blocks and nonnegative warmup")
    if block_size != 256:
        raise ValueError("This fixed-configuration comparison uses 256-sample blocks")
    rng = np.random.default_rng(421)
    reference = rng.normal(0, 0.06, (blocks + warmup, block_size))
    primary = 0.3 * reference + rng.normal(0, 0.04, reference.shape)
    voice = rng.normal(0, 0.08, 4096)
    profile = calibrate_voice(voice, 0.25 * voice, sample_rate)
    block_duration_ms = 1000 * block_size / sample_rate
    rows = []
    for mode in MODES:
        engine = SNIEngine(SNIConfig(sample_rate=sample_rate, block_size=block_size, mode=mode))
        if mode in ("spatial-reference", "full-sni"):
            engine.load_calibration(profile)
        timings = []
        for index, (left, right) in enumerate(zip(primary, reference, strict=True)):
            engine.process(left, right)
            if index >= warmup:
                timings.append(engine.last_block_ms)
        values = np.asarray(timings)
        rows.append(
            {
                "mode": mode,
                "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
                "p99_ms": float(np.percentile(values, 99)),
                "max_ms": float(values.max()),
                "p95_fraction_of_block": float(np.percentile(values, 95) / block_duration_ms),
            }
        )
    alignment_rows = []
    for lag in (0.0, sample_rate * 0.03, -sample_rate * 0.03):
        aligner = StreamingPairAligner(lag, sample_rate)
        timings = []
        for index, (left, right) in enumerate(zip(primary, reference, strict=True)):
            started = time.perf_counter_ns()
            aligner.process(left, right)
            if index >= warmup:
                timings.append((time.perf_counter_ns() - started) / 1_000_000)
        values = np.asarray(timings)
        alignment_rows.append(
            {
                "reference_lag_samples": lag,
                "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
                "p99_ms": float(np.percentile(values, 99)),
                "max_ms": float(values.max()),
            }
        )
    return {
        "scenario": "synthetic two-channel timing only; no audio device I/O",
        "sample_rate": sample_rate,
        "block_size": block_size,
        "block_duration_ms": block_duration_ms,
        "measured_blocks_per_mode": blocks,
        "warmup_blocks_per_mode": warmup,
        "system": system_report(),
        "modes": rows,
        "input_alignment": alignment_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.blocks, args.warmup)
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
