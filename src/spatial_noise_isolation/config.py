"""Validated settings shared by the library, CLI, and desktop interface."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Literal

Mode = Literal[
    "bypass",
    "manual-subtraction",
    "lms",
    "nlms",
    "leaky-nlms",
    "fdaf",
    "wiener",
    "spectral-subtraction",
    "spatial-reference",
    "full-sni",
]


@dataclass(frozen=True, slots=True)
class SNIConfig:
    sample_rate: int = 48_000
    block_size: int = 256
    fft_size: int = 1024
    hop_size: int = 256
    filter_length: int = 256
    mode: Mode = "nlms"
    adaptation_rate: float = 0.15
    regularization: float = 1e-6
    leakage: float = 1e-5
    suppression_strength: float = 0.8
    reference_gain: float = 1.0
    voice_protection: bool = True
    voice_threshold_db: float = 2.0

    def __post_init__(self) -> None:
        for name in ("sample_rate", "block_size", "fft_size", "hop_size", "filter_length"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in (
            "adaptation_rate",
            "regularization",
            "leakage",
            "suppression_strength",
            "reference_gain",
            "voice_threshold_db",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if type(self.voice_protection) is not bool:
            raise ValueError("voice_protection must be a boolean")
        if self.sample_rate <= 0 or self.block_size <= 0 or self.filter_length <= 0:
            raise ValueError("sample_rate, block_size and filter_length must be positive")
        if self.mode not in (
            "bypass",
            "manual-subtraction",
            "lms",
            "nlms",
            "leaky-nlms",
            "fdaf",
            "wiener",
            "spectral-subtraction",
            "spatial-reference",
            "full-sni",
        ):
            raise ValueError(f"Unsupported processing mode: {self.mode}")
        if self.fft_size < 2 or self.hop_size < 1 or self.fft_size % self.hop_size:
            raise ValueError("fft_size must be divisible by hop_size")
        if self.hop_size > self.fft_size // 2:
            raise ValueError("hop_size must not exceed half of fft_size")
        if (
            self.mode in ("wiener", "spectral-subtraction", "spatial-reference", "full-sni")
            and self.block_size != self.hop_size
        ):
            raise ValueError("Spectral modes require block_size == hop_size")
        if not 0 <= self.adaptation_rate < 2:
            raise ValueError("adaptation_rate must be in [0, 2)")
        if self.regularization <= 0 or not 0 <= self.leakage < 1:
            raise ValueError("regularization must be positive and leakage must be in [0, 1)")
        if not 0 <= self.suppression_strength <= 1:
            raise ValueError("suppression_strength must be in [0, 1]")
        if not 0 <= self.reference_gain <= 4:
            raise ValueError("reference_gain must be in [0, 4]")
        if not -60 <= self.voice_threshold_db <= 60:
            raise ValueError("voice_threshold_db must be in [-60, 60] dB")

    def updated(self, **changes: Any) -> "SNIConfig":
        return replace(self, **changes)
