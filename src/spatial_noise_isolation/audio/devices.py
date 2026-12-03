"""Device capabilities and local monitoring diagnostics via PortAudio."""

from typing import Any, cast

import sounddevice as sd


def resolve_device(identifier: str, *, input_channels: int = 0, output_channels: int = 0) -> int:
    """Resolve a PortAudio index or exact device name with channel validation."""
    if not identifier:
        raise ValueError("Audio device identifier must not be empty")
    devices = list(sd.query_devices())
    if identifier.isdecimal():
        index = int(identifier)
        if index >= len(devices):
            raise ValueError(f"Audio device index {index} is unavailable")
        info = devices[index]
        if (
            int(info["max_input_channels"]) < input_channels
            or int(info["max_output_channels"]) < output_channels
        ):
            raise ValueError(f"Audio device {index} does not expose the requested channels")
        return index
    matches = [
        index
        for index, info in enumerate(devices)
        if str(info["name"]).casefold() == identifier.casefold()
        and int(info["max_input_channels"]) >= input_channels
        and int(info["max_output_channels"]) >= output_channels
    ]
    if not matches:
        raise ValueError(f"No audio device named '{identifier}' supports the requested channels")
    if len(matches) > 1:
        raise ValueError(f"Audio device name '{identifier}' is ambiguous; use its index")
    return matches[0]


def resolve_monitor_device(identifier: str) -> int:
    """Choose a stereo monitoring output, rejecting the disabled BlackHole route."""
    index = resolve_device(identifier, output_channels=2)
    if "blackhole" in str(list(sd.query_devices())[index]["name"]).casefold():
        raise ValueError("BlackHole is disabled; choose headphones for local monitoring")
    return index


def inspect_devices() -> dict[str, Any]:
    """Probe actual devices without assuming names or hard-coded channel indices."""
    devices = list(sd.query_devices())
    apis = list(sd.query_hostapis())
    described = []
    input_candidates = []
    physical_input_candidates = []
    combined_input_candidates = []
    monitor_outputs = []
    for index, device in enumerate(devices):
        hostapi = int(device["hostapi"])
        name = str(device["name"])
        input_channels = int(device["max_input_channels"])
        output_channels = int(device["max_output_channels"])
        is_blackhole = "blackhole" in name.casefold()
        record = {
            "index": index,
            "name": name,
            "host_api": str(apis[hostapi]["name"]),
            "input_channels": input_channels,
            "output_channels": output_channels,
            "default_sample_rate": float(device["default_samplerate"]),
            "is_blackhole": is_blackhole,
        }
        if input_channels >= 1:
            supported = []
            for rate in (48_000, 44_100):
                try:
                    sd.check_input_settings(
                        device=index, channels=1, samplerate=rate, dtype="float32"
                    )
                except sd.PortAudioError:
                    continue
                supported.append(rate)
            record["tested_input_rates"] = supported
            input_candidates.append(record)
            if not is_blackhole:
                physical_input_candidates.append(record)
                if input_channels >= 2:
                    pair_rates = []
                    for rate in (48_000, 44_100):
                        try:
                            sd.check_input_settings(
                                device=index, channels=2, samplerate=rate, dtype="float32"
                            )
                        except sd.PortAudioError:
                            continue
                        pair_rates.append(rate)
                    record["tested_pair_input_rates"] = pair_rates
                if input_channels >= 3:
                    combined_rates = []
                    for rate in (48_000, 44_100):
                        try:
                            sd.check_input_settings(
                                device=index, channels=3, samplerate=rate, dtype="float32"
                            )
                        except sd.PortAudioError:
                            continue
                        combined_rates.append(rate)
                    record["tested_combined_input_rates"] = combined_rates
                    if combined_rates:
                        combined_input_candidates.append(record)
        if output_channels >= 2:
            supported_output = []
            for rate in (48_000, 44_100):
                try:
                    sd.check_output_settings(
                        device=index, channels=2, samplerate=rate, dtype="float32"
                    )
                except sd.PortAudioError:
                    continue
                supported_output.append(rate)
            record["tested_output_rates"] = supported_output
            if not is_blackhole:
                monitor_outputs.append(record)
        described.append(record)
    messages = []
    if not devices:
        messages.append(
            "Core Audio returned no audio devices. Check the connection and microphone access."
        )
    elif not physical_input_candidates:
        messages.append("No physical microphone input found. Check device connections and access.")
    elif len(physical_input_candidates) < 2 and not any(
        cast(int, item["input_channels"]) >= 2 for item in physical_input_candidates
    ):
        messages.append(
            "Only one usable microphone input was found. Select two inputs or one "
            "multi-channel device."
        )
    return {
        "devices": described,
        "input_candidates": input_candidates,
        "physical_input_candidates": physical_input_candidates,
        "combined_input_candidates": combined_input_candidates,
        "monitor_output_candidates": monitor_outputs,
        "messages": messages,
    }
