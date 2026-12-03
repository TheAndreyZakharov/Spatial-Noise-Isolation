"""Run the mathematical-core coverage gate in the project environment."""

import importlib
import sys

import coverage
import pytest

CORE_FILES = (
    "*/spatial_noise_isolation/core.py",
    "*/spatial_noise_isolation/config.py",
    "*/spatial_noise_isolation/calibration.py",
    "*/spatial_noise_isolation/synchronization.py",
    "*/spatial_noise_isolation/switching.py",
    "*/spatial_noise_isolation/dsp/*",
    "*/spatial_noise_isolation/metrics.py",
)


def main() -> int:
    # This macOS Python/NumPy combination cannot import its C extensions for the
    # first time while coverage tracing is active. Load dependencies first.
    for name in ("numpy", "scipy", "sounddevice", "soundfile"):
        importlib.import_module(name)
    tracer = coverage.Coverage(source=["spatial_noise_isolation"])
    tracer.start()
    result = pytest.main(["-q", "-p", "no:cov"])
    tracer.stop()
    tracer.save()
    percent = tracer.report(include=CORE_FILES, show_missing=True)
    if percent < 90:
        print(f"Core coverage {percent:.1f}% is below the required 90%", file=sys.stderr)
        return 1
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
