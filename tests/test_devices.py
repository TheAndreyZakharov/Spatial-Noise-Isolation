import pytest
import sounddevice as sd

from spatial_noise_isolation.audio import devices


def test_device_report_probes_inputs_without_requiring_blackhole(monkeypatch) -> None:
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Core Audio"}])
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [
            {
                "name": "SNI Aggregate",
                "hostapi": 0,
                "max_input_channels": 3,
                "max_output_channels": 0,
                "default_samplerate": 48_000,
            },
            {
                "name": "BlackHole 2ch",
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48_000,
            },
        ],
    )

    def check_input_settings(*, device, channels, samplerate, dtype):
        assert channels in (1, 2, 3)
        assert dtype == "float32"
        if samplerate == 44_100:
            raise sd.PortAudioError("unsupported")

    monkeypatch.setattr(sd, "check_input_settings", check_input_settings)
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kwargs: None)
    report = devices.inspect_devices()
    assert report["input_candidates"][0]["tested_input_rates"] == [48_000]
    assert report["combined_input_candidates"][0]["tested_combined_input_rates"] == [48_000]
    assert report["monitor_output_candidates"] == []
    assert len(report["physical_input_candidates"]) == 1
    assert len(report["combined_input_candidates"]) == 1
    assert report["messages"] == []
    assert devices.resolve_device("SNI Aggregate", input_channels=3) == 0
    assert devices.resolve_device("BlackHole 2ch", output_channels=2) == 1
    with pytest.raises(ValueError, match="BlackHole is disabled"):
        devices.resolve_monitor_device("BlackHole 2ch")
    assert devices.resolve_device("1", output_channels=2) == 1
    with pytest.raises(ValueError, match="requested channels"):
        devices.resolve_device("0", output_channels=2)


def test_blackhole_input_alone_does_not_count_as_microphone_pair(monkeypatch) -> None:
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Core Audio"}])
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [
            {
                "name": "BlackHole 2ch",
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 2,
                "default_samplerate": 48_000,
            }
        ],
    )
    monkeypatch.setattr(sd, "check_input_settings", lambda **_kwargs: None)
    monkeypatch.setattr(sd, "check_output_settings", lambda **_kwargs: None)
    report = devices.inspect_devices()
    assert report["physical_input_candidates"] == []
    assert report["combined_input_candidates"] == []
    assert "No physical microphone input" in report["messages"][0]


def test_separate_stereo_microphones_are_independent_inputs(monkeypatch) -> None:
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Core Audio"}])
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [
            {
                "name": name,
                "hostapi": 0,
                "max_input_channels": 2,
                "max_output_channels": 0,
                "default_samplerate": 48_000,
            }
            for name in ("MIC_TEST", "USB Audio CODEC")
        ],
    )
    monkeypatch.setattr(sd, "check_input_settings", lambda **_kwargs: None)
    report = devices.inspect_devices()
    assert len(report["physical_input_candidates"]) == 2
    assert report["combined_input_candidates"] == []
    assert report["messages"] == []


def test_three_channel_probe_does_not_hide_a_usable_two_channel_input(monkeypatch) -> None:
    monkeypatch.setattr(sd, "query_hostapis", lambda: [{"name": "Core Audio"}])
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [
            {
                "name": "Incomplete Aggregate",
                "hostapi": 0,
                "max_input_channels": 3,
                "max_output_channels": 0,
                "default_samplerate": 48_000,
            }
        ],
    )

    def check_input_settings(*, channels, **_kwargs):
        if channels == 3:
            raise sd.PortAudioError("third channel unavailable")

    monkeypatch.setattr(sd, "check_input_settings", check_input_settings)
    report = devices.inspect_devices()
    assert report["combined_input_candidates"] == []
    assert report["physical_input_candidates"][0]["tested_pair_input_rates"] == [48_000, 44_100]
