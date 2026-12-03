"""Local runtime and repository information for reproducible experiments."""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any


def system_report() -> dict[str, Any]:
    """Return runtime identity without querying the repository or network."""
    try:
        package_version = version("spatial-noise-isolation")
    except PackageNotFoundError:
        package_version = "source"
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "system": platform.system(),
        "macos_version": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "package_version": package_version,
    }
