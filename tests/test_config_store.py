import json
import sys

import numpy as np
import pytest
import soundfile as sf

from spatial_noise_isolation import SNIConfig, cli
from spatial_noise_isolation import config_store as store


def test_config_store_roundtrip_and_rejects_invalid_input(tmp_path) -> None:
    config = SNIConfig(
        mode="manual-subtraction",
        reference_gain=0.7,
        suppression_strength=1.0,
        voice_protection=False,
        filter_length=32,
    )
    source = store.save_config(config, tmp_path / "source.json")
    assert store.load_config(source) == config
    directory = tmp_path / "configs"
    imported = store.import_config(source, "room_a", directory)
    assert imported == directory / "room_a.json"
    assert store.list_configs(directory)[0]["mode"] == "manual-subtraction"
    exported = store.export_config("room_a", tmp_path / "export.json", directory)
    assert store.load_config(exported) == config
    with pytest.raises(FileExistsError):
        store.import_config(source, "room_a", directory)
    with pytest.raises(ValueError):
        store.import_config(source, "../outside", directory)
    (directory / "broken.json").write_text('{"regularization": NaN}')
    assert any(not row["valid"] for row in store.list_configs(directory))


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"schema_version": 2, "configuration": {}},
        {"schema_version": True, "configuration": {}},
        {"schema_version": 1, "configuration": []},
        {"regularization": float("nan")},
        {"unexpected": 1},
    ],
)
def test_config_loader_rejects_bad_schema_and_values(tmp_path, data) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        store.load_config(path)


def test_process_cli_uses_saved_config_and_explicit_override(tmp_path, monkeypatch, capsys) -> None:
    primary = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    reference = np.linspace(-0.1, 0.1, 256, dtype=np.float32)
    for name, samples in (("primary", primary), ("reference", reference)):
        sf.write(tmp_path / f"{name}.wav", samples, 48_000, subtype="FLOAT")
    config = store.save_config(
        SNIConfig(
            mode="manual-subtraction",
            reference_gain=2,
            suppression_strength=1,
            voice_protection=False,
        ),
        tmp_path / "config.json",
    )
    output = tmp_path / "result.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "process", "--primary", str(tmp_path / "primary.wav"),
            "--reference", str(tmp_path / "reference.wav"), "--output", str(output),
            "--config", str(config),
        ],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)["samples"] == 256
    actual, _ = sf.read(output, dtype="float32")
    np.testing.assert_allclose(actual, 0, atol=1e-7)

    output2 = tmp_path / "bypass.wav"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "process", "--primary", str(tmp_path / "primary.wav"),
            "--reference", str(tmp_path / "reference.wav"), "--output", str(output2),
            "--config", str(config), "--mode", "bypass",
        ],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    actual2, _ = sf.read(output2, dtype="float32")
    np.testing.assert_array_equal(actual2, primary)


def test_configs_cli_import_and_list(tmp_path, monkeypatch, capsys) -> None:
    source = store.save_config(SNIConfig(), tmp_path / "source.json")
    monkeypatch.setattr(store, "config_directory", lambda: tmp_path / "saved")
    monkeypatch.setattr(
        sys, "argv", ["sni", "configs", "import", "--source", str(source), "--name", "default"]
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)["config"].endswith("default.json")
    monkeypatch.setattr(sys, "argv", ["sni", "configs", "list"])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == "default"


def test_live_cli_applies_saved_config(tmp_path, monkeypatch, capsys) -> None:
    config = store.save_config(
        SNIConfig(mode="manual-subtraction", reference_gain=0.35, block_size=128),
        tmp_path / "live.json",
    )
    observed = []

    class FakeWorker:
        error = None
        recorder = None
        dropouts = 0
        output_underflows = 0
        output_overflows = 0
        output_clock_corrections = {}
        output_buffer_ms = {}

        def __init__(self, _device, _primary, _reference, settings, **_kwargs):
            observed.append(settings)

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(cli, "AudioWorker", FakeWorker)
    monkeypatch.setattr(cli, "resolve_device", lambda value, **_kwargs: int(value))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sni", "run", "--device", "1", "--primary-channel", "0",
            "--reference-channel", "1", "--config", str(config), "--duration", "0.001",
        ],
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert observed == [store.load_config(config)]
    assert json.loads(capsys.readouterr().out)["capture_dropouts"] == 0
