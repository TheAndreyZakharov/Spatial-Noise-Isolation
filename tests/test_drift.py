import json
import sys

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.cli import main
from spatial_noise_isolation.synchronization import (
    correct_apparent_drift,
    drift_parameters_from_report,
    estimate_relative_drift,
)


def test_estimates_controlled_clock_skew_from_stationary_common_source() -> None:
    rate = 48_000
    known_ppm = 120.0
    rng = np.random.default_rng(92)
    primary = rng.normal(0, 0.1, rate * 6)
    positions = np.arange(primary.size)
    reference = np.interp(
        positions * (1 - known_ppm / 1_000_000) - 12,
        positions,
        primary,
        left=0,
        right=0,
    )
    estimate = estimate_relative_drift(primary, reference, rate, max_delay_ms=5)
    assert estimate.apparent_ppm == pytest.approx(known_ppm, abs=10)
    assert estimate.fit_r_squared > 0.98
    assert estimate.valid_windows >= 10
    assert estimate.lag_end_samples > estimate.lag_start_samples


def test_rejects_drift_measurement_without_correlated_source() -> None:
    silence = np.zeros(96_000)
    with pytest.raises(ValueError, match="confident"):
        estimate_relative_drift(silence, silence, 48_000)


def test_drift_cli_exports_measured_json(tmp_path, monkeypatch) -> None:
    rate = 48_000
    rng = np.random.default_rng(93)
    primary = rng.normal(0, 0.1, rate * 3).astype(np.float32)
    positions = np.arange(primary.size)
    reference = np.interp(
        positions * (1 - 100 / 1_000_000) - 8,
        positions,
        primary,
        left=0,
        right=0,
    ).astype(np.float32)
    for name, samples in (("primary", primary), ("reference", reference)):
        sf.write(tmp_path / f"{name}.wav", samples, rate, subtype="FLOAT")
    output = tmp_path / "drift.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni",
            "drift",
            "--primary",
            str(tmp_path / "primary.wav"),
            "--reference",
            str(tmp_path / "reference.wav"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    report = json.loads(output.read_text())
    assert report["apparent_ppm"] == pytest.approx(100, abs=15)
    assert report["fit_r_squared"] > 0.9


def test_explicit_offline_drift_correction_reduces_bandlimited_alignment_error() -> None:
    rng = np.random.default_rng(319)
    samples = 96_000
    primary = np.convolve(rng.normal(0, 0.1, samples), np.ones(21) / 21, mode="same")
    indices = np.arange(samples)
    hardware_skew = 160 / 1_000_000
    reference = np.interp(
        indices * (1 - hardware_skew) - 9,
        indices,
        primary,
        left=0,
        right=0,
    )
    apparent_ppm = hardware_skew / (1 - hardware_skew) * 1_000_000
    lag_zero = 9 / (1 - hardware_skew)
    correction = correct_apparent_drift(reference, lag_zero, apparent_ppm)
    clean = primary[correction.start_sample : correction.stop_sample]
    uncorrected = reference[correction.start_sample : correction.stop_sample]
    before = np.sqrt(np.mean((clean - uncorrected) ** 2))
    after = np.sqrt(np.mean((clean - correction.aligned_reference) ** 2))
    assert after < before * 0.2
    assert correction.start_sample == 0
    assert correction.stop_sample < samples


def test_drift_report_parameters_and_cli_alignment(tmp_path, monkeypatch, capsys) -> None:
    rate = 48_000
    samples = 2048
    primary = np.sin(2 * np.pi * 500 * np.arange(samples) / rate).astype(np.float32)
    reference = np.interp(np.arange(samples) - 8, np.arange(samples), primary, left=0)
    for name, values in (("primary", primary), ("reference", reference)):
        sf.write(tmp_path / f"{name}.wav", values, rate, subtype="FLOAT")
    report = {
        "sample_rate": rate,
        "apparent_ppm": 0.0,
        "lag_start_samples": 8.0,
        "times_s": [0.25, 0.75, 1.25, 1.75],
        "median_confidence": 8.0,
        "fit_r_squared": 0.99,
        "valid_windows": 4,
    }
    assert drift_parameters_from_report(report, rate) == (8.0, 0.0)
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(report))
    directory = tmp_path / "aligned"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "align", "--primary", str(tmp_path / "primary.wav"),
            "--reference", str(tmp_path / "reference.wav"),
            "--drift-report", str(path), "--directory", str(directory),
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    output_primary, _ = sf.read(directory / "primary.wav", dtype="float32")
    output_reference, _ = sf.read(directory / "reference.wav", dtype="float32")
    np.testing.assert_allclose(output_reference, output_primary, atol=1e-6)
    assert json.loads(capsys.readouterr().out)["samples"] == samples - 8
    assert (directory / "alignment.json").is_file()
    report["fit_r_squared"] = 0.2
    with pytest.raises(ValueError, match="reliable"):
        drift_parameters_from_report(report, rate)
    with pytest.raises(ValueError, match="ppm"):
        correct_apparent_drift(reference, 0, 20_000)
