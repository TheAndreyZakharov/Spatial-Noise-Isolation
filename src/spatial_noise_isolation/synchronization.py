"""Acoustic offset estimation and causal alignment for recorded signal pairs."""

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .dsp.analysis import gcc_phat
from .dsp.fractional_delay import VariableFractionalDelayLine


@dataclass(frozen=True, slots=True)
class DelayEstimate:
    reference_lag_samples: float
    reference_lag_ms: float
    confidence: float


@dataclass(frozen=True, slots=True)
class DriftEstimate:
    """Observed change of acoustic lag; only a fixed source identifies clock drift."""

    apparent_ppm: float
    lag_start_samples: float
    lag_end_samples: float
    fit_r_squared: float
    median_confidence: float
    valid_windows: int
    times_s: tuple[float, ...]
    lags_samples: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class DriftCorrection:
    """Valid aligned reference excerpt, indexed on the original primary timeline."""

    aligned_reference: NDArray[np.float32]
    start_sample: int
    stop_sample: int
    lag_at_zero_samples: float
    apparent_ppm: float


def correct_apparent_drift(
    reference: ArrayLike, lag_at_zero_samples: float, apparent_ppm: float
) -> DriftCorrection:
    """Evaluate reference[(1 + ppm/1e6) * n + lag0] on valid sample indices.

    This is an explicitly requested offline resampling operation, not an
    automatic estimate of a moving acoustic scene or a live clock bridge.
    """
    values = np.asarray(reference, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Reference must be finite mono audio with at least two samples")
    if not math.isfinite(lag_at_zero_samples) or not math.isfinite(apparent_ppm):
        raise ValueError("Lag and apparent ppm must be finite")
    if abs(apparent_ppm) > 10_000:
        raise ValueError("Apparent drift exceeds the supported ±10,000 ppm range")
    ratio = 1 + apparent_ppm / 1_000_000
    start = max(0, math.ceil(-lag_at_zero_samples / ratio))
    stop = min(values.size, math.floor((values.size - 1 - lag_at_zero_samples) / ratio) + 1)
    if stop - start < 2:
        raise ValueError("The correction leaves fewer than two valid samples")
    positions = ratio * np.arange(start, stop, dtype=np.float64) + lag_at_zero_samples
    corrected = np.interp(positions, np.arange(values.size), values).astype(np.float32)
    return DriftCorrection(corrected, start, stop, lag_at_zero_samples, apparent_ppm)


def drift_parameters_from_report(report: dict[str, Any], sample_rate: int) -> tuple[float, float]:
    """Convert a trustworthy stationary-source lag report to lag at sample zero."""
    if type(report.get("sample_rate")) is not int or report["sample_rate"] != sample_rate:
        raise ValueError("Drift report sample rate does not match the audio files")
    try:
        ppm = float(report["apparent_ppm"])
        lag_start = float(report["lag_start_samples"])
        first_time = float(report["times_s"][0])
        confidence = float(report["median_confidence"])
        fit = float(report["fit_r_squared"])
        windows = int(report["valid_windows"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Drift report is incomplete or malformed") from exc
    if (
        not all(map(math.isfinite, (ppm, lag_start, first_time, confidence, fit)))
        or confidence < 5
        or fit < 0.9
        or windows < 4
        or first_time < 0
    ):
        raise ValueError("Drift report is not sufficiently reliable for correction")
    lag_zero = lag_start - ppm * sample_rate * first_time / 1_000_000
    return lag_zero, ppm


def estimate_delay(
    primary: ArrayLike, reference: ArrayLike, sample_rate: int, max_delay_ms: float = 30
) -> DelayEstimate:
    lag, confidence, _ = gcc_phat(primary, reference, sample_rate, max_delay_ms)
    return DelayEstimate(lag, 1000 * lag / sample_rate, confidence)


def estimate_relative_drift(
    primary: ArrayLike,
    reference: ArrayLike,
    sample_rate: int,
    *,
    window_seconds: float = 0.25,
    step_seconds: float = 0.5,
    max_delay_ms: float = 30,
    min_confidence: float = 5,
) -> DriftEstimate:
    """Fit a lag trend from repeated GCC-PHAT estimates of a fixed common source.

    The ppm value describes apparent lag change, which may also be caused by
    source movement. It must not be used as an automatic correction without a
    controlled stationary-source calibration.
    """
    x = np.asarray(primary, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or sample_rate <= 0:
        raise ValueError("Expected equal mono signals at a positive sample rate")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Drift input must be finite")
    if window_seconds <= 0 or step_seconds <= 0 or max_delay_ms <= 0 or min_confidence < 0:
        raise ValueError("Invalid drift analysis settings")
    window = int(window_seconds * sample_rate)
    step = int(step_seconds * sample_rate)
    if window < 256 or step < 1 or len(x) < window + 3 * step:
        raise ValueError("Drift analysis needs at least four time windows")
    times = []
    lags = []
    confidences = []
    for start in range(0, len(x) - window + 1, step):
        lag, confidence, _ = gcc_phat(
            x[start : start + window], y[start : start + window], sample_rate, max_delay_ms
        )
        if confidence >= min_confidence:
            times.append((start + window / 2) / sample_rate)
            lags.append(lag)
            confidences.append(confidence)
    if len(times) < 4:
        raise ValueError("Too few confident windows for a drift estimate")
    t = np.asarray(times)
    d = np.asarray(lags)
    slope, intercept = np.polyfit(t, d, 1)
    predicted = slope * t + intercept
    variance = float(np.sum((d - d.mean()) ** 2))
    residual = float(np.sum((d - predicted) ** 2))
    r_squared = 1 - residual / variance if variance > 1e-12 else 1.0
    return DriftEstimate(
        apparent_ppm=float(slope * 1_000_000 / sample_rate),
        lag_start_samples=float(predicted[0]),
        lag_end_samples=float(predicted[-1]),
        fit_r_squared=r_squared,
        median_confidence=float(np.median(confidences)),
        valid_windows=len(times),
        times_s=tuple(float(value) for value in t),
        lags_samples=tuple(float(value) for value in d),
    )


def align_causally(
    primary: ArrayLike, reference: ArrayLike, reference_lag_samples: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Align a pair without consulting samples later than either output index.

    Positive lag delays the primary channel; negative lag delays the reference.
    The leading gap is filled with zero and both outputs retain original length.
    """
    a = np.asarray(primary, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape:
        raise ValueError("Expected equally sized mono signals")
    shift = abs(reference_lag_samples)
    if shift >= a.size:
        raise ValueError("Delay must be shorter than the signal")
    if reference_lag_samples > 0:
        return np.pad(a[:-shift], (shift, 0)), b.copy()
    if reference_lag_samples < 0:
        return a.copy(), np.pad(b[:-shift], (shift, 0))
    return a.copy(), b.copy()


class StreamingPairAligner:
    """Causally align a pair with explicit user-controlled lag changes."""

    def __init__(self, reference_lag_samples: float, sample_rate: int) -> None:
        if sample_rate <= 0 or not math.isfinite(reference_lag_samples):
            raise ValueError("Invalid input alignment settings")
        if abs(reference_lag_samples) > sample_rate * 0.03:
            raise ValueError("Input lag must be within ±30 ms")
        self.sample_rate = sample_rate
        self.reference_lag_samples = float(reference_lag_samples)
        maximum = math.ceil(sample_rate * 0.03)
        self.primary = VariableFractionalDelayLine(max(reference_lag_samples, 0), maximum)
        self.reference = VariableFractionalDelayLine(max(-reference_lag_samples, 0), maximum)

    def set_lag(self, reference_lag_samples: float, transition_samples: int) -> None:
        """Queue a smooth change for the next input block; no acoustic auto-tracking."""
        if not math.isfinite(reference_lag_samples) or (
            abs(reference_lag_samples) > self.sample_rate * 0.03
        ):
            raise ValueError("Input lag must be finite and within ±30 ms")
        self.primary.set_delay(max(reference_lag_samples, 0), transition_samples)
        self.reference.set_delay(max(-reference_lag_samples, 0), transition_samples)
        self.reference_lag_samples = float(reference_lag_samples)

    def process(
        self, primary: ArrayLike, reference: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        left = np.asarray(primary, dtype=np.float64)
        right = np.asarray(reference, dtype=np.float64)
        if left.ndim != 1 or right.shape != left.shape or not left.size:
            raise ValueError("Expected equal nonempty mono alignment blocks")
        return self.primary.process(left), self.reference.process(right)

    @staticmethod
    def _line_checkpoint(prefix: str, line: VariableFractionalDelayLine) -> dict[str, np.ndarray]:
        return {
            f"sync_{prefix}_history": line.history.copy(),
            f"sync_{prefix}_delay": np.asarray(line.delay, dtype=np.float64),
            f"sync_{prefix}_start_delay": np.asarray(line.start_delay, dtype=np.float64),
            f"sync_{prefix}_target_delay": np.asarray(line.target_delay, dtype=np.float64),
            f"sync_{prefix}_transition_remaining": np.asarray(
                line.transition_remaining, dtype=np.int64
            ),
            f"sync_{prefix}_transition_total": np.asarray(line.transition_total, dtype=np.int64),
            f"sync_{prefix}_queued": np.asarray(line.queued_delay is not None),
            f"sync_{prefix}_queued_delay": np.asarray(line.queued_delay or 0.0, dtype=np.float64),
        }

    def export_checkpoint(self) -> dict[str, np.ndarray]:
        result = {
            "sync_version": np.asarray(2, dtype=np.int64),
            "sync_reference_lag": np.asarray(self.reference_lag_samples, dtype=np.float64),
        }
        result.update(self._line_checkpoint("primary", self.primary))
        result.update(self._line_checkpoint("reference", self.reference))
        return result

    @staticmethod
    def _scalar(state: dict[str, np.ndarray], name: str, dtype: np.dtype) -> object:
        value = np.asarray(state[name])
        if value.shape != () or value.dtype != dtype:
            raise ValueError(f"Invalid input alignment checkpoint: {name}")
        return value.item()

    def _restore_line(
        self, state: dict[str, np.ndarray], prefix: str, line: VariableFractionalDelayLine
    ) -> None:
        history = np.asarray(state[f"sync_{prefix}_history"])
        if history.shape != line.history.shape or history.dtype != line.history.dtype:
            raise ValueError(f"Invalid input alignment checkpoint: {prefix} history")
        if not np.all(np.isfinite(history)):
            raise ValueError(f"Non-finite input alignment checkpoint: {prefix} history")
        fields: dict[str, float] = {
            name: cast(float, self._scalar(state, f"sync_{prefix}_{name}", np.dtype("float64")))
            for name in ("delay", "start_delay", "target_delay", "queued_delay")
        }
        remaining = self._scalar(
            state, f"sync_{prefix}_transition_remaining", np.dtype("int64")
        )
        total = self._scalar(state, f"sync_{prefix}_transition_total", np.dtype("int64"))
        queued = self._scalar(state, f"sync_{prefix}_queued", np.dtype("bool"))
        if (
            any(
                not math.isfinite(value) or not 0 <= value <= line.max_delay_samples
                for value in fields.values()
            )
            or not isinstance(remaining, int)
            or not isinstance(total, int)
            or not 0 <= remaining <= total
            or not isinstance(queued, bool)
        ):
            raise ValueError(f"Invalid input alignment transition state: {prefix}")
        line.history[:] = history
        line.delay = float(fields["delay"])
        line.start_delay = float(fields["start_delay"])
        line.target_delay = float(fields["target_delay"])
        line.transition_remaining = remaining
        line.transition_total = total
        line.queued_delay = float(fields["queued_delay"]) if queued else None

    def import_checkpoint(self, state: dict[str, np.ndarray]) -> None:
        old_keys = {"sync_reference_lag", "sync_primary_history", "sync_reference_history"}
        lag = self._scalar(state, "sync_reference_lag", np.dtype("float64"))
        if lag != self.reference_lag_samples:
            raise ValueError("Input alignment lag does not match checkpoint")
        maximum = self.primary.max_delay_samples
        candidate_primary = VariableFractionalDelayLine(
            max(self.reference_lag_samples, 0), maximum
        )
        candidate_reference = VariableFractionalDelayLine(
            max(-self.reference_lag_samples, 0), maximum
        )
        if set(state) == old_keys:
            for prefix, line in (
                ("primary", candidate_primary), ("reference", candidate_reference)
            ):
                history = np.asarray(state[f"sync_{prefix}_history"])
                if (
                    history.ndim != 1
                    or history.dtype != np.float64
                    or history.size > line.history.size
                    or not np.all(np.isfinite(history))
                ):
                    raise ValueError(f"Invalid legacy input alignment checkpoint: {prefix}")
                line.history[: history.size] = history
        else:
            expected = set(self.export_checkpoint())
            if (
                set(state) != expected
                or self._scalar(state, "sync_version", np.dtype("int64")) != 2
            ):
                raise ValueError("Input alignment checkpoint fields do not match")
            self._restore_line(state, "primary", candidate_primary)
            self._restore_line(state, "reference", candidate_reference)
        self.primary = candidate_primary
        self.reference = candidate_reference
