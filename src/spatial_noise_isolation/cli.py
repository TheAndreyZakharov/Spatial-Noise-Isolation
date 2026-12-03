"""Command-line access to real device enumeration and offline processing."""

import argparse
import json
import logging
import math
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import cast, get_args

import numpy as np
import sounddevice as sd
import soundfile as sf

from . import SNIConfig, SNIEngine
from .audio.devices import inspect_devices, resolve_device, resolve_monitor_device
from .audio.live import AudioWorker
from .audio.monitor import SOURCES, MonitorSource
from .calibration import AcousticProfile
from .calibration_io import calibrate_files
from .config import Mode
from .config_store import export_config, import_config, list_configs, load_config
from .experiments.benchmark import compare_modes, compare_session_segment
from .experiments.export_audio import export_session_audio
from .experiments.offline import process_with_traces
from .experiments.offline import stream_engine as _stream_engine
from .experiments.sweep import (
    SWEEP_PARAMETERS,
    compare_configurations,
    expand_variants,
    load_session_target,
)
from .logging_setup import configure_logging, log_event
from .profiles import export_profile, import_profile, list_profiles
from .switching import TRANSITION_BLOCKS
from .synchronization import (
    StreamingPairAligner,
    correct_apparent_drift,
    drift_parameters_from_report,
    estimate_relative_drift,
)
from .system_info import system_report


def _mono(path: Path) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if samples.ndim != 1:
        raise ValueError(f"{path}: expected a mono audio file")
    return samples, sample_rate


def _replay(args: argparse.Namespace) -> int:
    session = args.session
    configuration = json.loads((session / "configuration.json").read_text(encoding="utf-8"))
    metadata = json.loads((session / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(configuration, dict) or not isinstance(metadata, dict):
        raise ValueError("Session configuration and metadata must be JSON objects")
    config = SNIConfig(**configuration)
    if args.mode is not None:
        config = config.updated(mode=args.mode)
    if args.strength is not None:
        config = config.updated(suppression_strength=args.strength)
    primary, reference, sample_rate = _matching_pair(
        session / "primary.wav", session / "reference.wav"
    )
    if sample_rate != config.sample_rate:
        raise ValueError("Session sample rate does not match configuration")
    engine = SNIEngine(config)
    input_lag = float(metadata.get("input_lag_samples", 0.0))
    aligner = StreamingPairAligner(input_lag, sample_rate)
    profile = args.profile or (session / "calibration.json")
    loaded_profile = None
    if profile.exists():
        loaded_profile = AcousticProfile.load(profile)
        if config.mode in ("spatial-reference", "full-sni"):
            engine.load_calibration(loaded_profile)
    checkpoint_path = session / "state.npz"
    checkpoint_restored = False
    if (
        args.mode is None
        and args.strength is None
        and args.profile is None
        and checkpoint_path.exists()
    ):
        try:
            with np.load(checkpoint_path, allow_pickle=False) as stored:
                saved = {name: stored[name] for name in stored.files}
                engine.import_checkpoint(
                    {name: value for name, value in saved.items() if not name.startswith("sync_")}
                )
                sync_state = {
                    name: value for name, value in saved.items() if name.startswith("sync_")
                }
                if sync_state:
                    aligner.import_checkpoint(sync_state)
                elif input_lag != 0:
                    raise ValueError("Recording is missing input alignment state")
        except (zipfile.BadZipFile, EOFError) as exc:
            raise ValueError("Session DSP checkpoint is damaged") from exc
        checkpoint_restored = True
        recorded_start = metadata.get(
            "dsp_sample_index_at_start", metadata.get("capture_sample_index_at_start")
        )
        if recorded_start is not None and engine.get_state().processed_samples != recorded_start:
            raise ValueError("Checkpoint sample index does not match session metadata")
    elif metadata.get("checkpoint_file") is not None and not checkpoint_path.exists():
        raise ValueError("Session DSP checkpoint is missing")
    events: dict[int, float] = {}
    lag_events: dict[int, float] = {}
    mode_events: dict[int, Mode] = {}
    transition_blocks = metadata.get("mode_transition_blocks", TRANSITION_BLOCKS)
    if type(transition_blocks) is not int or not 1 <= transition_blocks <= 100:
        raise ValueError("Invalid session mode transition length")
    recorded_lag_events = metadata.get("input_lag_events", [])
    if not isinstance(recorded_lag_events, list):
        raise ValueError("Session input_lag_events must be an array")
    for event in recorded_lag_events:
        if not isinstance(event, dict):
            raise ValueError("Invalid session input lag event")
        index = int(event["sample_index"])
        lag = float(event["input_lag_samples"])
        if index < 0 or index % config.block_size or not np.isfinite(lag):
            raise ValueError("Invalid session input lag event")
        lag_events[index] = lag
    if args.mode is None and args.strength is None:
        recorded_events = metadata.get("parameter_events", [])
        if not isinstance(recorded_events, list):
            raise ValueError("Session parameter_events must be an array")
        for event in recorded_events:
            if not isinstance(event, dict):
                raise ValueError("Invalid session parameter event")
            index = int(event["sample_index"])
            strength = float(event["suppression_strength"])
            if index < 0 or index % config.block_size or not 0 <= strength <= 1:
                raise ValueError("Invalid session parameter event")
            events[index] = strength
    if args.mode is None:
        recorded_mode_events = metadata.get("mode_events", [])
        if not isinstance(recorded_mode_events, list):
            raise ValueError("Session mode_events must be an array")
        for event in recorded_mode_events:
            if not isinstance(event, dict):
                raise ValueError("Invalid session mode event")
            index = int(event["sample_index"])
            mode = event["mode"]
            if (
                index < 0 or index % config.block_size
                or mode not in get_args(Mode) or index in mode_events
            ):
                raise ValueError("Invalid session mode event")
            recorded_latency = event.get("latency_samples")
            if recorded_latency is not None:
                expected_latency = SNIEngine(config.updated(mode=cast(Mode, mode))).latency_samples
                if type(recorded_latency) is not int or recorded_latency != expected_latency:
                    raise ValueError("Session mode event latency does not match the mode")
            mode_events[index] = cast(Mode, mode)
    output = _stream_engine(
        primary, reference, engine, events, align_output=False, input_aligner=aligner,
        input_lag_events=lag_events,
        mode_events=mode_events,
        mode_profile=loaded_profile,
        mode_transition_blocks=transition_blocks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, output, sample_rate, subtype="FLOAT")
    comparison: dict[str, float] = {}
    recorded_path = session / "processed.wav"
    if recorded_path.exists():
        recorded, recorded_rate = _mono(recorded_path)
        if recorded_rate == sample_rate and recorded.shape == output.shape:
            difference = output.astype(np.float64) - recorded.astype(np.float64)
            comparison = {
                "max_abs_difference": float(np.max(np.abs(difference))),
                "rms_difference": float(np.sqrt(np.mean(difference**2))),
            }
    print(
        json.dumps(
            {
                "output": str(args.output),
                "samples": len(output),
                "mode": config.mode,
                "replay_state_reset_at_session_start": not checkpoint_restored,
                "recording_state_restored": checkpoint_restored,
                "output_timeline": "live-causal",
                "input_lag_samples": input_lag,
                "recording_dropped_blocks": metadata.get("dropped_blocks", 0),
                **comparison,
            }
        )
    )
    return 0


def _profiles(args: argparse.Namespace) -> int:
    if args.profile_command == "list":
        result: object = list_profiles()
    elif args.profile_command == "import":
        result = {"profile": str(import_profile(args.source, args.name))}
    else:
        result = {"output": str(export_profile(args.name, args.output))}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _configs(args: argparse.Namespace) -> int:
    if args.config_command == "list":
        result: object = list_configs()
    elif args.config_command == "import":
        result = {"config": str(import_config(args.source, args.name))}
    else:
        result = {"output": str(export_config(args.name, args.output))}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _config_from_args(
    args: argparse.Namespace, *, file_sample_rate: int | None = None
) -> SNIConfig:
    config = load_config(args.config) if args.config is not None else SNIConfig()
    if file_sample_rate is not None and args.config is not None:
        if config.sample_rate != file_sample_rate:
            raise ValueError("Configuration sample rate does not match the audio files")
    changes = {}
    if file_sample_rate is not None:
        changes["sample_rate"] = file_sample_rate
    for option, field in (
        ("sample_rate", "sample_rate"),
        ("mode", "mode"),
        ("strength", "suppression_strength"),
        ("reference_gain", "reference_gain"),
        ("block_size", "block_size"),
    ):
        value = getattr(args, option, None)
        if value is not None:
            if (
                field == "sample_rate"
                and file_sample_rate is not None
                and value != file_sample_rate
            ):
                raise ValueError("Requested sample rate does not match the audio files")
            changes[field] = value
    return config.updated(**changes)


def _drift(args: argparse.Namespace) -> int:
    primary, reference, sample_rate = _matching_pair(args.primary, args.reference)
    estimate = estimate_relative_drift(
        primary,
        reference,
        sample_rate,
        window_seconds=args.window_seconds,
        step_seconds=args.step_seconds,
    )
    report = {
        "sample_rate": sample_rate,
        **asdict(estimate),
        "interpretation": (
            "Apparent lag trend; only a stationary common source supports "
            "a clock-drift interpretation"
        ),
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


def _align(args: argparse.Namespace) -> int:
    primary, reference, sample_rate = _matching_pair(args.primary, args.reference)
    if args.drift_report is not None:
        if args.lag_at_zero_samples is not None or args.apparent_ppm is not None:
            raise ValueError("Choose either --drift-report or explicit lag and ppm")
        report = json.loads(args.drift_report.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("Drift report must be a JSON object")
        lag_zero, ppm = drift_parameters_from_report(report, sample_rate)
    else:
        if args.lag_at_zero_samples is None or args.apparent_ppm is None:
            raise ValueError(
                "Provide --drift-report or both --lag-at-zero-samples and --apparent-ppm"
            )
        lag_zero, ppm = args.lag_at_zero_samples, args.apparent_ppm
    correction = correct_apparent_drift(reference, lag_zero, ppm)
    directory = args.directory
    directory.mkdir(parents=True)
    sf.write(
        directory / "primary.wav",
        primary[correction.start_sample : correction.stop_sample],
        sample_rate,
        subtype="FLOAT",
    )
    sf.write(
        directory / "reference.wav", correction.aligned_reference, sample_rate, subtype="FLOAT"
    )
    details = {
        "sample_rate": sample_rate,
        "samples": correction.stop_sample - correction.start_sample,
        "trim_start_sample": correction.start_sample,
        "trim_stop_sample": correction.stop_sample,
        "lag_at_zero_samples": lag_zero,
        "apparent_ppm": ppm,
        "drift_report": str(args.drift_report) if args.drift_report is not None else None,
        "interpretation": (
            "Explicit offline correction for a controlled stationary-source estimate; "
            "not an automatic live synchronization or proof of clock drift"
        ),
    }
    (directory / "alignment.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"directory": str(directory), **details}, ensure_ascii=False))
    return 0


def _matching_pair(primary_path: Path, reference_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    primary, primary_rate = _mono(primary_path)
    reference, reference_rate = _mono(reference_path)
    if primary_rate != reference_rate or primary.shape != reference.shape:
        raise ValueError("Input files must have the same sample rate and length")
    if not len(primary):
        raise ValueError("Input files must not be empty")
    return primary, reference, primary_rate


def _multichannel_pair(
    path: Path, primary_channel: int, reference_channel: int
) -> tuple[np.ndarray, np.ndarray, int]:
    if primary_channel < 0 or reference_channel < 0 or primary_channel == reference_channel:
        raise ValueError("Choose two distinct nonnegative input channels")
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if samples.size == 0 or samples.shape[1] <= max(primary_channel, reference_channel):
        raise ValueError("Input file is empty or does not contain the selected channels")
    return samples[:, primary_channel], samples[:, reference_channel], rate


def _process(args: argparse.Namespace) -> int:
    if args.report is not None and (
        args.report.suffix.lower() != ".json" or args.report == args.output
    ):
        raise ValueError("Process report must be a separate .json file")
    source_paths = [path for path in (args.input, args.primary, args.reference) if path is not None]
    source_resolved = {path.resolve() for path in source_paths}
    protected = {*source_resolved, args.output.resolve()}
    if args.output.resolve() in source_resolved:
        raise ValueError("Output audio must be separate from the input files")
    if args.report is not None:
        if args.report.resolve() in protected:
            raise ValueError("Process report must not overwrite input or output audio")
        protected.add(args.report.resolve())
    if args.intermediates is not None:
        track_names = (
            "primary", "reference", "processed_live", "aligned_primary",
            "estimated_noise", "removed", "processed_reference", "adaptive_output",
        )
        candidates = [args.intermediates / f"{name}.wav" for name in track_names]
        candidates.append(args.intermediates / "tracks.json")
        if any(path.resolve() in protected for path in candidates):
            raise ValueError("Intermediate export must not overwrite an input, output or report")
        if any(path.exists() for path in candidates):
            raise ValueError("Intermediate export directory already contains stage tracks")
    if args.input is not None:
        if args.primary is not None or args.reference is not None:
            raise ValueError("Use either --input or --primary with --reference")
        primary, reference, primary_rate = _multichannel_pair(
            args.input, args.primary_channel, args.reference_channel
        )
    else:
        if args.primary is None or args.reference is None:
            raise ValueError("Process needs --input or both --primary and --reference")
        primary, reference, primary_rate = _matching_pair(args.primary, args.reference)
    engine = SNIEngine(_config_from_args(args, file_sample_rate=primary_rate))
    if args.profile is not None:
        engine.load_calibration(AcousticProfile.load(args.profile))
    traces: dict[str, np.ndarray] = {}
    if args.intermediates is not None:
        output, traces = process_with_traces(primary, reference, engine)
    else:
        output = _stream_engine(primary, reference, engine)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, output, primary_rate, subtype="FLOAT")
    if args.intermediates is not None:
        args.intermediates.mkdir(parents=True, exist_ok=True)
        for name, samples in traces.items():
            sf.write(args.intermediates / f"{name}.wav", samples, primary_rate, subtype="FLOAT")
        (args.intermediates / "tracks.json").write_text(
            json.dumps({
                "sample_rate": primary_rate,
                "samples": len(primary),
                "timeline": "live-causal",
                "algorithmic_latency_samples": engine.latency_samples,
                "tracks": sorted(traces),
                "processed_output": str(args.output),
                "processed_output_latency_removed": True,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.report is not None:
        metrics = {
            name: value if not isinstance(value, float) or math.isfinite(value) else str(value)
            for name, value in engine.get_metrics().items()
        }
        report = {
            "input": str(args.input) if args.input is not None else None,
            "primary": str(args.primary) if args.primary is not None else None,
            "reference": str(args.reference) if args.reference is not None else None,
            "primary_channel": args.primary_channel if args.input is not None else None,
            "reference_channel": args.reference_channel if args.input is not None else None,
            "output": str(args.output),
            "profile": str(args.profile) if args.profile is not None else None,
            "configuration": asdict(engine.config),
            "sample_rate": primary_rate,
            "samples": len(output),
            "algorithmic_latency_samples": engine.latency_samples,
            "output_latency_removed": True,
            "intermediates": (
                str(args.intermediates) if args.intermediates is not None else None
            ),
            "metrics": metrics,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "output": str(args.output), "samples": len(output),
                "sample_rate": primary_rate,
                "report": str(args.report) if args.report is not None else None,
                "intermediates": (
                    str(args.intermediates) if args.intermediates is not None else None
                ),
            }
        )
    )
    return 0


def _devices() -> int:
    print(json.dumps([dict(device) for device in sd.query_devices()], ensure_ascii=False, indent=2))
    return 0


def _doctor(args: argparse.Namespace) -> int:
    report = inspect_devices()
    report["system"] = system_report()
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    physical_inputs = report["physical_input_candidates"]
    pair_available = any(item.get("tested_pair_input_rates") for item in physical_inputs)
    pair_available |= any(
        set(left.get("tested_input_rates", [])) & set(right.get("tested_input_rates", []))
        for index, left in enumerate(physical_inputs)
        for right in physical_inputs[index + 1 :]
    )
    combined_available = any(
        item.get("tested_combined_input_rates") for item in report["combined_input_candidates"]
    )
    return 0 if pair_available or combined_available else 1


def _calibrate(args: argparse.Namespace) -> int:
    profile = calibrate_files(
        args.primary,
        args.reference,
        start_s=args.start_seconds,
        duration_s=args.duration_seconds,
    )
    profile.save(args.output)
    print(
        json.dumps(
            {
                "profile": str(args.output),
                "reference_lag_samples": profile.reference_lag_samples,
                "delay_confidence": profile.delay_confidence,
                "primary_rms_dbfs": profile.primary_rms_dbfs,
                "reference_rms_dbfs": profile.reference_rms_dbfs,
                "voice_band_coherence": profile.voice_band_coherence,
                "quality_flags": profile.quality_flags,
            }
        )
    )
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    if args.session is not None:
        if args.primary is not None or args.reference is not None:
            raise ValueError("Use either --session or --primary with --reference")
        report = compare_session_segment(
            args.session,
            args.clean,
            args.start_seconds,
            args.duration_seconds,
            args.profile,
        )
    else:
        if args.primary is None or args.reference is None:
            raise ValueError("Benchmark needs --session or both --primary and --reference")
        primary, reference, sample_rate = _matching_pair(args.primary, args.reference)
        clean, clean_rate = _mono(args.clean)
        if clean_rate != sample_rate or clean.shape != primary.shape:
            raise ValueError("Clean target must match the sample rate and length of the inputs")
        report = compare_modes(primary, reference, clean, sample_rate, args.profile)
    report_path = args.output / "benchmark.json" if not args.output.suffix else args.output
    if report_path.suffix.lower() != ".json":
        raise ValueError("Benchmark report must be a .json file or a directory")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    try:
        from .experiments.reports import export_benchmark_report
    except ImportError as exc:
        raise RuntimeError("Benchmark charts require the 'reports' package extra") from exc
    exports = export_benchmark_report(report, report_path)
    print(json.dumps({"report": str(report_path), "exports": [str(path) for path in exports]}))
    return 0


def _sweep(args: argparse.Namespace) -> int:
    if args.session is not None:
        if args.primary is not None or args.reference is not None:
            raise ValueError("Use either --session or --primary with --reference")
        primary, reference, clean, sample_rate, start_frame = load_session_target(
            args.session, args.clean, args.start_seconds, args.duration_seconds
        )
    else:
        if args.primary is None or args.reference is None:
            raise ValueError("Sweep needs --session or both --primary and --reference")
        primary, reference, sample_rate = _matching_pair(args.primary, args.reference)
        clean, clean_rate = _mono(args.clean)
        if clean_rate != sample_rate or clean.shape != primary.shape:
            raise ValueError("Clean target must match the sample rate and length of the inputs")
        start_frame = 0
    named = (
        [(path.stem, load_config(path)) for path in args.config]
        if args.config
        else [("default", SNIConfig(sample_rate=sample_rate))]
    )
    variants = expand_variants(named, args.parameter, args.values)
    profile = AcousticProfile.load(args.profile) if args.profile is not None else None
    report = compare_configurations(
        primary, reference, clean, sample_rate, variants, profile
    )
    report.update(
        {
            "session": str(args.session) if args.session is not None else None,
            "primary": str(args.primary) if args.primary is not None else None,
            "reference": str(args.reference) if args.reference is not None else None,
            "clean_target": str(args.clean),
            "start_frame": start_frame,
            "config_files": [str(path) for path in args.config],
            "parameter": args.parameter,
            "values": args.values,
            "profile": str(args.profile) if args.profile is not None else None,
        }
    )
    report_path = args.output / "sweep.json" if not args.output.suffix else args.output
    if report_path.suffix.lower() != ".json":
        raise ValueError("Sweep report must be a .json file or a directory")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    try:
        from .experiments.reports import export_benchmark_report
    except ImportError as exc:
        raise RuntimeError("Sweep charts require the 'reports' package extra") from exc
    exports = export_benchmark_report(report, report_path)
    print(json.dumps({"report": str(report_path), "exports": [str(path) for path in exports]}))
    return 0


def _live(args: argparse.Namespace) -> int:
    if args.duration is not None and args.duration <= 0:
        raise ValueError("Duration must be positive")
    profile = AcousticProfile.load(args.profile) if args.profile is not None else None
    input_device = resolve_device(args.device, input_channels=args.primary_channel + 1)
    reference_device = resolve_device(
        args.reference_device or args.device, input_channels=args.reference_channel + 1
    )
    if input_device == reference_device and args.primary_channel == args.reference_channel:
        raise ValueError("Primary and reference channels must be different on the same device")
    monitor_device = (
        resolve_monitor_device(args.monitor_device)
        if args.monitor_device is not None
        else None
    )
    worker = AudioWorker(
        input_device,
        args.primary_channel,
        args.reference_channel,
        _config_from_args(args),
        output_devices=(),
        profile=profile,
        monitor_device=monitor_device,
        monitor_source=cast(MonitorSource, args.monitor_source),
        input_lag_samples=args.input_lag_samples,
        reference_device=reference_device,
    )
    recording_directory = args.directory if args.command == "record" else None
    worker.start()
    try:
        if recording_directory is not None:
            worker.start_recording(recording_directory)
        started = time.monotonic()
        try:
            while args.duration is None or time.monotonic() - started < args.duration:
                if worker.error is not None:
                    raise RuntimeError(worker.error)
                if worker.recorder is not None and worker.recorder.error is not None:
                    raise RuntimeError(f"Recording failed: {worker.recorder.error}")
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
    finally:
        worker.stop()
    print(
        json.dumps(
            {
                "recording": str(recording_directory) if recording_directory else None,
                "capture_dropouts": worker.dropouts,
                "output_underflows": worker.output_underflows,
                "output_overflows": worker.output_overflows,
                "output_clock_corrections_ppm": worker.output_clock_corrections,
                "output_buffer_ms": worker.output_buffer_ms,
            }
        )
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="sni", description="Spatial Noise Isolation")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="List audio devices")
    doctor = commands.add_parser("doctor", help="Check audio devices and routing")
    doctor.add_argument("--output", type=Path, help="Save a JSON diagnostic report")
    commands.add_parser("system", help="Show Python, macOS, and package information")
    commands.add_parser("info", help="Alias for system information")
    profiles = commands.add_parser("profiles", help="Manage local acoustic profiles")
    profile_actions = profiles.add_subparsers(dest="profile_command", required=True)
    profile_actions.add_parser("list", help="List stored profiles")
    import_action = profile_actions.add_parser("import", help="Validate and import a profile")
    import_action.add_argument("--source", type=Path, required=True)
    import_action.add_argument("--name")
    export_action = profile_actions.add_parser("export", help="Export a stored profile")
    export_action.add_argument("--name", required=True)
    export_action.add_argument("--output", type=Path, required=True)
    configs = commands.add_parser("configs", help="Manage local DSP configurations")
    config_actions = configs.add_subparsers(dest="config_command", required=True)
    config_actions.add_parser("list", help="List stored configurations")
    import_configuration = config_actions.add_parser("import", help="Validate and import a config")
    import_configuration.add_argument("--source", type=Path, required=True)
    import_configuration.add_argument("--name")
    export_configuration = config_actions.add_parser("export", help="Export a stored config")
    export_configuration.add_argument("--name", required=True)
    export_configuration.add_argument("--output", type=Path, required=True)
    commands.add_parser("monitor", help="Open the live desktop monitor")
    calibrate = commands.add_parser(
        "calibrate", help="Estimate profile from clean voice recordings"
    )
    calibrate.add_argument("--primary", type=Path, required=True)
    calibrate.add_argument("--reference", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--start-seconds", type=float, default=0)
    calibrate.add_argument("--duration-seconds", type=float, default=10)
    drift = commands.add_parser(
        "drift", help="Estimate apparent lag drift in a fixed-source recording"
    )
    drift.add_argument("--primary", type=Path, required=True)
    drift.add_argument("--reference", type=Path, required=True)
    drift.add_argument("--output", type=Path)
    drift.add_argument("--window-seconds", type=float, default=0.25)
    drift.add_argument("--step-seconds", type=float, default=0.5)
    align = commands.add_parser("align", help="Apply an explicit offline lag and drift correction")
    align.add_argument("--primary", type=Path, required=True)
    align.add_argument("--reference", type=Path, required=True)
    align.add_argument("--drift-report", type=Path)
    align.add_argument("--lag-at-zero-samples", type=float)
    align.add_argument("--apparent-ppm", type=float)
    align.add_argument("--directory", "--output", type=Path, required=True)
    process = commands.add_parser("process", help="Process synchronized mono or multichannel audio")
    process.add_argument("--primary", type=Path)
    process.add_argument("--reference", type=Path)
    process.add_argument(
        "--input", type=Path, help="Multichannel audio containing both microphones"
    )
    process.add_argument("--primary-channel", type=int, default=0)
    process.add_argument("--reference-channel", type=int, default=1)
    process.add_argument("--output", type=Path, required=True)
    process.add_argument(
        "--report", type=Path, help="Save configuration and measured processing metrics"
    )
    process.add_argument(
        "--intermediates", type=Path,
        help="Export causal DSP stage tracks as Float32 WAV into this directory",
    )
    process.add_argument("--config", type=Path, help="Saved DSP configuration")
    process.add_argument(
        "--mode",
        choices=[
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
        ],
        default=None,
    )
    process.add_argument("--strength", type=float)
    process.add_argument("--reference-gain", type=float)
    process.add_argument("--block-size", type=int)
    process.add_argument("--profile", type=Path, help="Clean-voice calibration profile")
    replay = commands.add_parser("replay", help="Reprocess a recorded session from fresh DSP state")
    replay.add_argument("--session", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--mode", choices=get_args(Mode))
    replay.add_argument("--strength", type=float)
    replay.add_argument("--profile", type=Path)
    audio_export = commands.add_parser(
        "export-audio", help="Export recorded tracks as WAV or FLAC"
    )
    audio_export.add_argument("--session", type=Path, required=True)
    audio_export.add_argument("--output", type=Path, required=True)
    audio_export.add_argument("--tracks", nargs="+", default=["processed"])
    audio_export.add_argument("--subtype", choices=["PCM_16", "PCM_24", "FLOAT"], default="FLOAT")
    benchmark = commands.add_parser("benchmark", help="Compare modes with a clean reference")
    benchmark.add_argument("--session", type=Path, help="Recorded session directory")
    benchmark.add_argument("--primary", type=Path)
    benchmark.add_argument("--reference", type=Path)
    benchmark.add_argument("--clean", type=Path, required=True)
    benchmark.add_argument("--output", "--export", type=Path, required=True)
    benchmark.add_argument("--start-seconds", type=float, default=0)
    benchmark.add_argument("--duration-seconds", type=float, default=10)
    benchmark.add_argument(
        "--compare-all", action="store_true", help="Compare all available modes (default)"
    )
    benchmark.add_argument("--profile", type=Path, help="Include calibrated Full SNI")
    sweep = commands.add_parser(
        "sweep", help="Compare saved DSP configurations or sweep one parameter"
    )
    sweep.add_argument("--session", type=Path, help="Recorded session directory")
    sweep.add_argument("--primary", type=Path)
    sweep.add_argument("--reference", type=Path)
    sweep.add_argument("--clean", type=Path, required=True)
    sweep.add_argument(
        "--config", type=Path, action="append", default=[],
        help="Repeat for each saved configuration",
    )
    sweep.add_argument("--parameter", choices=SWEEP_PARAMETERS)
    sweep.add_argument("--values", type=float, nargs="+")
    sweep.add_argument("--profile", type=Path)
    sweep.add_argument("--start-seconds", type=float, default=0)
    sweep.add_argument("--duration-seconds", type=float, default=10)
    sweep.add_argument("--output", type=Path, required=True)
    for name, help_text in (
        ("run", "Process live audio until interrupted"),
        ("record", "Record a live session until interrupted"),
    ):
        live = commands.add_parser(name, help=help_text)
        live.add_argument("--device", required=True)
        live.add_argument(
            "--reference-device",
            help="Separate reference microphone device; defaults to --device",
        )
        live.add_argument("--primary-channel", type=int, required=True)
        live.add_argument("--reference-channel", type=int, required=True)
        live.add_argument("--config", type=Path, help="Saved DSP configuration")
        live.add_argument("--sample-rate", type=int)
        live.add_argument(
            "--mode",
            choices=[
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
            ],
            default=None,
        )
        live.add_argument("--profile", type=Path)
        live.add_argument("--reference-gain", type=float)
        live.add_argument(
            "--input-lag-samples", type=float, default=0.0,
            help="Manual reference lag; positive delays primary, negative delays reference",
        )
        live.add_argument("--monitor-device")
        live.add_argument("--monitor-source", choices=SOURCES, default="processed")
        live.add_argument("--duration", type=float, help="Optional duration in seconds")
        if name == "record":
            live.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()
    log_event(logging.INFO, "command_started", "CLI command started", command=args.command)
    try:
        if args.command == "devices":
            code = _devices()
        elif args.command == "doctor":
            code = _doctor(args)
        elif args.command in ("system", "info"):
            print(json.dumps(system_report(), ensure_ascii=False, indent=2))
            code = 0
        elif args.command == "profiles":
            code = _profiles(args)
        elif args.command == "configs":
            code = _configs(args)
        elif args.command == "monitor":
            from .desktop import main as desktop_main

            desktop_main()
            return
        elif args.command == "calibrate":
            code = _calibrate(args)
        elif args.command == "drift":
            code = _drift(args)
        elif args.command == "align":
            code = _align(args)
        elif args.command == "benchmark":
            code = _benchmark(args)
        elif args.command == "sweep":
            code = _sweep(args)
        elif args.command == "replay":
            code = _replay(args)
        elif args.command == "export-audio":
            result = export_session_audio(
                args.session, args.output, tuple(args.tracks), args.subtype
            )
            print(json.dumps(result, ensure_ascii=False))
            code = 0
        elif args.command in ("run", "record"):
            code = _live(args)
        else:
            code = _process(args)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, sd.PortAudioError) as exc:
        log_event(
            logging.ERROR,
            "command_failed",
            "CLI command failed",
            command=args.command,
            error_type=type(exc).__name__,
        )
        print(f"sni: {exc}", file=sys.stderr)
        code = 2
    log_event(
        logging.INFO if code == 0 else logging.WARNING,
        "command_finished",
        "CLI command finished",
        command=args.command,
        status=code,
    )
    raise SystemExit(code)
