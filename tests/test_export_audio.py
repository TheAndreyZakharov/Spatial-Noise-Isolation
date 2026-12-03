import json
import sys

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation.cli import main
from spatial_noise_isolation.experiments.export_audio import export_session_audio
from spatial_noise_isolation.experiments.session import TRACKS


@pytest.mark.parametrize(
    ("suffix", "subtype"),
    [(".wav", "FLOAT"), (".wav", "PCM_16"), (".wav", "PCM_24"), (".flac", "PCM_16")],
)
def test_session_export_preserves_selected_channel_order(tmp_path, suffix, subtype) -> None:
    session = tmp_path / "session"
    session.mkdir()
    frames = 9000
    primary = np.linspace(-0.5, 0.5, frames, dtype=np.float32)
    reference = np.linspace(0.3, -0.3, frames, dtype=np.float32)
    for name, values in (
        ("primary", primary),
        ("reference", reference),
        ("processed", primary - reference),
    ):
        sf.write(session / f"{name}.wav", values, 48_000, subtype="FLOAT")
    output = tmp_path / f"result{suffix}"
    result = export_session_audio(session, output, ("reference", "primary"), subtype)
    exported, rate = sf.read(output, dtype="float32", always_2d=True)
    assert exported.shape == (frames, 2)
    assert rate == 48_000
    tolerance = 1e-6 if subtype == "FLOAT" else 4e-5
    np.testing.assert_allclose(exported[:, 0], reference, atol=tolerance)
    np.testing.assert_allclose(exported[:, 1], primary, atol=tolerance)
    assert result["clipped_samples"] == 0


def test_session_export_rejects_missing_track_and_float_flac(tmp_path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    for name in ("primary", "reference", "processed"):
        sf.write(session / f"{name}.wav", np.zeros(256, dtype=np.float32), 48_000)
    with pytest.raises(ValueError, match="no tracks"):
        export_session_audio(session, tmp_path / "invalid.wav", ("unknown",))
    with pytest.raises(ValueError, match="FLAC"):
        export_session_audio(session, tmp_path / "invalid.flac", ("processed",), "FLOAT")


def test_session_export_rejects_more_than_eight_flac_channels(tmp_path) -> None:
    session = tmp_path / "ten-tracks"
    session.mkdir()
    for name in TRACKS:
        sf.write(session / f"{name}.wav", np.zeros(256, dtype=np.float32), 48_000)
    with pytest.raises(ValueError, match="at most eight"):
        export_session_audio(session, tmp_path / "all.flac", TRACKS, "PCM_24")


def test_export_audio_cli_emits_machine_readable_result(tmp_path, monkeypatch, capsys) -> None:
    session = tmp_path / "session"
    session.mkdir()
    for name in ("primary", "reference", "processed"):
        sf.write(session / f"{name}.wav", np.zeros(256, dtype=np.float32), 48_000)
    output = tmp_path / "result.flac"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "export-audio", "--session", str(session), "--output", str(output),
            "--tracks", "primary", "reference", "--subtype", "PCM_24",
        ],
    )
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tracks"] == ["primary", "reference"]
    assert sf.info(output).channels == 2
