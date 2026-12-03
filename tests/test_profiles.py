import json
import sys

import numpy as np
import pytest

from spatial_noise_isolation import cli, profiles
from spatial_noise_isolation.calibration import calibrate_voice


def test_profile_store_validates_import_and_export(tmp_path) -> None:
    rng = np.random.default_rng(83)
    voice = rng.normal(0, 0.1, 4096)
    source = tmp_path / "source.json"
    calibrate_voice(voice, 0.3 * voice, 48_000).save(source)
    store = tmp_path / "profiles"
    imported = profiles.import_profile(source, "my_voice", store)
    rows = profiles.list_profiles(store)
    assert imported == store / "my_voice.json"
    assert rows[0]["name"] == "my_voice"
    assert rows[0]["sample_rate"] == 48_000
    output = tmp_path / "export.json"
    profiles.export_profile("my_voice", output, store)
    assert output.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        profiles.import_profile(source, "my_voice", store)
    with pytest.raises(ValueError):
        profiles.import_profile(source, "../outside", store)
    (store / "invalid.json").write_text("not json")
    assert any(not row["valid"] for row in profiles.list_profiles(store))


def test_profiles_cli_lists_imported_profile(tmp_path, monkeypatch, capsys) -> None:
    rng = np.random.default_rng(84)
    voice = rng.normal(0, 0.1, 4096)
    source = tmp_path / "voice.json"
    calibrate_voice(voice, 0.25 * voice, 48_000).save(source)
    monkeypatch.setattr(profiles, "profile_directory", lambda: tmp_path / "store")
    monkeypatch.setattr(
        sys, "argv", ["sni", "profiles", "import", "--source", str(source), "--name", "test"]
    )
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)["profile"].endswith("test.json")
    monkeypatch.setattr(sys, "argv", ["sni", "profiles", "list"])
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == "test"
