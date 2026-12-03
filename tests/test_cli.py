import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation import SNIConfig, SNIEngine, cli
from spatial_noise_isolation.cli import main


def test_process_wav_roundtrip(tmp_path, monkeypatch, capsys) -> None:
    source = tmp_path / "primary.wav"
    reference = tmp_path / "reference.wav"
    destination = tmp_path / "processed.wav"
    rng = np.random.default_rng(9)
    samples = rng.normal(0, 0.1, 1024).astype(np.float32)
    sf.write(source, samples, 48_000, subtype="FLOAT")
    sf.write(reference, samples, 48_000, subtype="FLOAT")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "process",
            "--primary",
            str(source),
            "--reference",
            str(reference),
            "--output",
            str(destination),
            "--mode",
            "bypass",
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    actual, rate = sf.read(destination, dtype="float32")
    np.testing.assert_array_equal(actual, samples)
    assert rate == 48_000
    assert json.loads(capsys.readouterr().out)["samples"] == 1024


def test_process_multichannel_file_and_write_report(tmp_path, monkeypatch, capsys) -> None:
    rng = np.random.default_rng(912)
    primary = rng.normal(0, 0.1, 1024).astype(np.float32)
    reference = rng.normal(0, 0.1, 1024).astype(np.float32)
    audio = tmp_path / "microphones.wav"
    sf.write(audio, np.column_stack((reference, primary)), 48_000, subtype="FLOAT")
    output = tmp_path / "processed.wav"
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "sni", "process", "--input", str(audio), "--primary-channel", "1",
        "--reference-channel", "0", "--mode", "bypass", "--output", str(output),
        "--report", str(report_path),
    ])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    processed, rate = sf.read(output, dtype="float32")
    np.testing.assert_array_equal(processed, primary)
    assert rate == 48_000
    report = json.loads(report_path.read_text())
    assert report["samples"] == 1024
    assert report["primary_channel"] == 1
    assert report["reference_channel"] == 0
    assert report["algorithmic_latency_samples"] == 0
    assert report["configuration"]["mode"] == "bypass"
    assert json.loads(capsys.readouterr().out)["report"] == str(report_path)


def test_process_rejects_bad_multichannel_selection(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "mono.wav"
    sf.write(audio, np.zeros(1024, dtype=np.float32), 48_000, subtype="FLOAT")
    monkeypatch.setattr(sys, "argv", [
        "sni", "process", "--input", str(audio), "--primary-channel", "0",
        "--reference-channel", "1", "--output", str(tmp_path / "out.wav"),
    ])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2
    assert not (tmp_path / "out.wav").exists()


def test_process_exports_causal_stage_tracks(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(913)
    primary = rng.normal(0, 0.1, 2048).astype(np.float32)
    reference = rng.normal(0, 0.1, 2048).astype(np.float32)
    source = tmp_path / "primary.wav"
    noise = tmp_path / "reference.wav"
    sf.write(source, primary, 48_000, subtype="FLOAT")
    sf.write(noise, reference, 48_000, subtype="FLOAT")
    output = tmp_path / "processed.wav"
    traces = tmp_path / "stages"
    monkeypatch.setattr(sys, "argv", [
        "sni", "process", "--primary", str(source), "--reference", str(noise),
        "--mode", "wiener", "--output", str(output), "--intermediates", str(traces),
    ])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    details = json.loads((traces / "tracks.json").read_text())
    assert details["timeline"] == "live-causal"
    assert details["algorithmic_latency_samples"] == 768
    assert details["samples"] == len(primary)
    assert set(details["tracks"]) == {
        "primary", "reference", "processed_live", "aligned_primary",
        "estimated_noise", "removed",
    }
    processed, _rate = sf.read(output, dtype="float32")
    causal, _rate = sf.read(traces / "processed_live.wav", dtype="float32")
    aligned, _rate = sf.read(traces / "aligned_primary.wav", dtype="float32")
    removed, _rate = sf.read(traces / "removed.wav", dtype="float32")
    assert processed.shape == causal.shape == primary.shape
    assert not np.array_equal(processed, causal)
    np.testing.assert_allclose(aligned - causal, removed, atol=1e-6)
    with pytest.raises(SystemExit) as repeated:
        main()
    assert repeated.value.code == 2


def test_calibrate_cli_uses_selected_interval(tmp_path, monkeypatch, capsys) -> None:
    rng = np.random.default_rng(115)
    voice = rng.normal(0, 0.1, 4096).astype(np.float32)
    for name, samples in (("primary", voice), ("reference", 0.25 * voice)):
        sf.write(tmp_path / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    profile = tmp_path / "profile.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "calibrate",
            "--primary",
            str(tmp_path / "primary.wav"),
            "--reference",
            str(tmp_path / "reference.wav"),
            "--duration-seconds",
            "0.08",
            "--output",
            str(profile),
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert profile.is_file()
    assert json.loads(capsys.readouterr().out)["profile"] == str(profile)


def test_benchmark_uses_real_clean_reference(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(13)
    clean = rng.normal(0, 0.05, 2048).astype(np.float32)
    reference = rng.normal(0, 0.05, 2048).astype(np.float32)
    primary = clean + 0.4 * reference
    files = [tmp_path / name for name in ("primary.wav", "reference.wav", "clean.wav")]
    for path, samples in zip(files, (primary, reference, clean), strict=True):
        sf.write(path, samples, 48_000, subtype="FLOAT")
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "benchmark",
            "--primary",
            str(files[0]),
            "--reference",
            str(files[1]),
            "--clean",
            str(files[2]),
            "--output",
            str(report),
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    data = json.loads(report.read_text())
    assert data["samples"] == len(clean)
    assert {row["mode"] for row in data["results"]} == {
        "bypass",
        "manual-subtraction",
        "lms",
        "nlms",
        "leaky-nlms",
        "fdaf",
        "wiener",
        "spectral-subtraction",
    }
    for suffix in (".csv", ".md", ".html", ".png", ".svg"):
        assert report.with_suffix(suffix).is_file()
    assert report.with_suffix(".png").read_bytes().startswith(b"\x89PNG")


def test_benchmark_accepts_recorded_session_and_export_directory(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(316)
    clean = rng.normal(0, 0.06, 1024).astype(np.float32)
    noise = rng.normal(0, 0.01, 1024).astype(np.float32)
    session = tmp_path / "session"
    session.mkdir()
    for name, samples in (
        ("primary", clean + noise),
        ("reference", noise),
        ("processed", clean + noise),
    ):
        sf.write(session / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    target = tmp_path / "clean.wav"
    sf.write(target, clean, 48_000, subtype="FLOAT")
    directory = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "benchmark", "--session", str(session), "--clean", str(target),
            "--compare-all", "--export", str(directory), "--duration-seconds", "0.01",
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    report = json.loads((directory / "benchmark.json").read_text())
    assert report["start_frame"] == 0
    assert report["samples"] == 480
    assert len(report["results"]) == 8
    assert (directory / "benchmark.png").is_file()


@pytest.mark.parametrize("mode", ["wiener", "fdaf"])
def test_fixed_block_processing_preserves_file_length_with_partial_final_hop(
    tmp_path, monkeypatch, mode
) -> None:
    rng = np.random.default_rng(14)
    primary = rng.normal(0, 0.1, 1025).astype(np.float32)
    source = tmp_path / "primary.wav"
    reference = tmp_path / "reference.wav"
    output = tmp_path / "processed.wav"
    sf.write(source, primary, 48_000, subtype="FLOAT")
    sf.write(reference, np.zeros_like(primary), 48_000, subtype="FLOAT")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "process",
            "--primary",
            str(source),
            "--reference",
            str(reference),
            "--output",
            str(output),
            "--mode",
            mode,
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    actual, _ = sf.read(output, dtype="float32")
    assert len(actual) == len(primary)
    np.testing.assert_allclose(actual, primary, atol=1e-7)


def test_record_command_uses_live_worker_and_explicit_directory(
    tmp_path, monkeypatch, capsys
) -> None:
    events = []

    class FakeWorker:
        error = None
        dropouts = 0
        output_underflows = 0
        output_overflows = 0
        output_clock_corrections = {}
        output_buffer_ms = {}
        recorder = None

        def __init__(self, *args, **kwargs):
            events.append(
                ("configured", args[0], kwargs["output_devices"], kwargs["input_lag_samples"])
            )

        def start(self):
            events.append("started")

        def start_recording(self, directory):
            events.append(("recording", directory))

        def stop(self):
            events.append("stopped")

    monkeypatch.setattr(cli, "AudioWorker", FakeWorker)
    monkeypatch.setattr(cli, "resolve_device", lambda value, **_kwargs: int(value))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "record",
            "--device",
            "2",
            "--primary-channel",
            "0",
            "--reference-channel",
            "1",
            "--duration",
            "0.01",
            "--directory",
            str(tmp_path / "session"),
            "--input-lag-samples",
            "3.5",
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert events == [
        ("configured", 2, (), 3.5),
        "started",
        ("recording", tmp_path / "session"),
        "stopped",
    ]
    assert json.loads(capsys.readouterr().out)["recording"] == str(tmp_path / "session")


def test_live_cli_rejects_external_output_route(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", [
        "sni", "run", "--device", "0", "--primary-channel", "0",
        "--reference-channel", "1", "--output-device", "2",
    ])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_replay_applies_recorded_parameter_event(tmp_path, monkeypatch, capsys) -> None:
    session = tmp_path / "session"
    session.mkdir()
    config = SNIConfig(
        mode="manual-subtraction",
        suppression_strength=1,
        reference_gain=1,
        voice_protection=False,
    )
    (session / "configuration.json").write_text(json.dumps(asdict(config)))
    (session / "metadata.json").write_text(
        json.dumps({"parameter_events": [{"sample_index": 256, "suppression_strength": 0}]})
    )
    samples = np.full(512, 0.2, dtype=np.float32)
    for name in ("primary", "reference"):
        sf.write(session / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    sf.write(session / "processed.wav", np.zeros_like(samples), 48_000, subtype="FLOAT")
    output = tmp_path / "replayed.wav"
    monkeypatch.setattr(
        sys, "argv", ["sni", "replay", "--session", str(session), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    actual, _ = sf.read(output, dtype="float32")
    np.testing.assert_allclose(actual[:256], 0, atol=1e-7)
    np.testing.assert_allclose(actual[256:], 0.05, atol=1e-7)
    report = json.loads(capsys.readouterr().out)
    assert report["replay_state_reset_at_session_start"] is True
    assert report["max_abs_difference"] == pytest.approx(0.05, abs=1e-6)


def test_replay_preserves_live_spectral_latency(tmp_path, monkeypatch, capsys) -> None:
    session = tmp_path / "spectral-session"
    session.mkdir()
    config = SNIConfig(mode="wiener", voice_protection=False, suppression_strength=0)
    (session / "configuration.json").write_text(json.dumps(asdict(config)))
    (session / "metadata.json").write_text(json.dumps({"parameter_events": []}))
    rng = np.random.default_rng(501)
    primary = rng.normal(0, 0.1, 2048).astype(np.float32)
    reference = np.zeros_like(primary)
    engine = SNIEngine(config)
    live_output = np.concatenate(
        [
            engine.process(primary[index : index + 256], reference[index : index + 256])
            for index in range(0, len(primary), 256)
        ]
    )
    for name, values in (
        ("primary", primary),
        ("reference", reference),
        ("processed", live_output),
    ):
        sf.write(session / f"{name}.wav", values, 48_000, subtype="FLOAT")
    output = tmp_path / "replayed-spectral.wav"
    monkeypatch.setattr(
        sys, "argv", ["sni", "replay", "--session", str(session), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    replayed, _ = sf.read(output, dtype="float32")
    np.testing.assert_allclose(replayed, live_output, atol=1e-7)
    report = json.loads(capsys.readouterr().out)
    assert report["output_timeline"] == "live-causal"
    assert report["max_abs_difference"] < 1e-7


def test_doctor_exports_machine_readable_report(tmp_path, monkeypatch, capsys) -> None:
    report = {
        "devices": [],
        "input_candidates": [],
        "physical_input_candidates": [{"tested_input_rates": [48_000]}],
        "combined_input_candidates": [{"tested_combined_input_rates": [48_000]}],
        "blackhole_outputs": [],
        "messages": [],
    }
    monkeypatch.setattr(cli, "inspect_devices", lambda: report)
    monkeypatch.setattr(cli, "system_report", lambda: {"python_version": "3.12"})
    destination = tmp_path / "doctor.json"
    monkeypatch.setattr(sys, "argv", ["sni", "doctor", "--output", str(destination)])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert json.loads(destination.read_text())["system"]["python_version"] == "3.12"
    assert json.loads(capsys.readouterr().out)["system"]["python_version"] == "3.12"


def test_doctor_accepts_two_separate_inputs_without_aggregate_device(monkeypatch, capsys) -> None:
    report = {
        "devices": [],
        "physical_input_candidates": [
            {"tested_input_rates": [48_000]},
            {"tested_input_rates": [48_000]},
        ],
        "combined_input_candidates": [],
        "messages": [],
    }
    monkeypatch.setattr(cli, "inspect_devices", lambda: report)
    monkeypatch.setattr(cli, "system_report", lambda: {})
    assert cli._doctor(SimpleNamespace(output=None)) == 0
    assert json.loads(capsys.readouterr().out)["physical_input_candidates"] == report[
        "physical_input_candidates"
    ]
