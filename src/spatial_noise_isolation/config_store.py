"""Validated, versioned local DSP configuration storage."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import SNIConfig

SCHEMA_VERSION = 1


def config_directory() -> Path:
    return Path.home() / "Library/Application Support/SpatialNoiseIsolation/config"


def load_config(path: Path) -> SNIConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    if "schema_version" in data:
        if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported configuration schema version")
        data = data.get("configuration")
        if not isinstance(data, dict):
            raise ValueError("Configuration payload must be a JSON object")
    try:
        return SNIConfig(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid configuration fields: {exc}") from exc


def save_config(config: SNIConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            {"schema_version": SCHEMA_VERSION, "configuration": asdict(config)},
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")
    return path


def _name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Configuration name must contain only letters, numbers, '-' or '_'")
    return value


def save_named_config(config: SNIConfig, name: str, directory: Path | None = None) -> Path:
    root = directory or config_directory()
    return save_config(config, root / f"{_name(name)}.json")


def list_configs(directory: Path | None = None) -> list[dict[str, Any]]:
    root = directory or config_directory()
    if not root.exists():
        return []
    rows = []
    for path in sorted(root.glob("*.json")):
        try:
            config = load_config(path)
        except (OSError, ValueError, TypeError) as exc:
            rows.append({"name": path.stem, "path": str(path), "valid": False, "error": str(exc)})
            continue
        rows.append(
            {
                "name": path.stem,
                "path": str(path),
                "valid": True,
                "mode": config.mode,
                "sample_rate": config.sample_rate,
                "block_size": config.block_size,
            }
        )
    return rows


def import_config(source: Path, name: str | None = None, directory: Path | None = None) -> Path:
    config = load_config(source)
    root = directory or config_directory()
    return save_config(config, root / f"{_name(name or source.stem)}.json")


def export_config(name: str, destination: Path, directory: Path | None = None) -> Path:
    root = directory or config_directory()
    config = load_config(root / f"{_name(name)}.json")
    return save_config(config, destination)
