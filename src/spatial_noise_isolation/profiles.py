"""Validated local acoustic-profile storage shared by the CLI and desktop UI."""

import re
from pathlib import Path
from typing import Any

from .calibration import AcousticProfile


def profile_directory() -> Path:
    return Path.home() / "Library/Application Support/SpatialNoiseIsolation/profiles"


def _name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Profile name must contain only letters, numbers, '-' or '_'")
    return value


def list_profiles(directory: Path | None = None) -> list[dict[str, Any]]:
    root = directory or profile_directory()
    if not root.exists():
        return []
    profiles = []
    for path in sorted(root.glob("*.json")):
        try:
            profile = AcousticProfile.load(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            profiles.append(
                {"name": path.stem, "path": str(path), "valid": False, "error": str(exc)}
            )
            continue
        profiles.append(
            {
                "name": path.stem,
                "path": str(path),
                "valid": True,
                "sample_rate": profile.sample_rate,
                "fft_size": profile.fft_size,
                "hop_size": profile.hop_size,
                "reference_lag_samples": profile.reference_lag_samples,
                "delay_confidence": profile.delay_confidence,
            }
        )
    return profiles


def import_profile(source: Path, name: str | None = None, directory: Path | None = None) -> Path:
    AcousticProfile.load(source)
    root = directory or profile_directory()
    destination = root / f"{_name(name or source.stem)}.json"
    root.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as file:
        file.write(source.read_bytes())
    return destination


def export_profile(name: str, destination: Path, directory: Path | None = None) -> Path:
    root = directory or profile_directory()
    source = root / f"{_name(name)}.json"
    AcousticProfile.load(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as file:
        file.write(source.read_bytes())
    return destination
