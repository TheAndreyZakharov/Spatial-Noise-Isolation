"""Explicit, bounded, background recording of live experiment tracks."""

import csv
import json
import logging
import queue
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from ..logging_setup import log_event


class RecordFrame(Protocol):
    primary: NDArray[np.float32]
    reference: NDArray[np.float32]
    aligned_primary: NDArray[np.float32]
    output: NDArray[np.float32]
    removed: NDArray[np.float32]
    estimated_noise: NDArray[np.float32]
    processed_reference: NDArray[np.float32]
    adaptive_output: NDArray[np.float32]
    synchronized_primary: NDArray[np.float32]
    synchronized_reference: NDArray[np.float32]
    input_adc_time: float | None
    callback_time: float | None


class SessionRecorder:
    """Write diagnostic Float32 WAV tracks without I/O in the audio callback.

    A full queue drops a recording block and increments metadata. The live DSP
    stream continues. Call ``stop`` to drain the queue and close files.
    """

    def __init__(
        self,
        directory: Path,
        sample_rate: int,
        metadata: dict[str, object],
        configuration: dict[str, object] | None = None,
        allow_mode_switch: bool = False,
    ):
        if directory.exists():
            raise FileExistsError(f"Recording directory already exists: {directory}")
        directory.mkdir(parents=True)
        self.directory = directory
        self.sample_rate = sample_rate
        self.metadata = dict(metadata)
        self._started_at = datetime.now(UTC)
        self.metadata["started_utc"] = self._started_at.isoformat()
        if configuration is not None:
            (directory / "configuration.json").write_text(
                json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        self.queue: queue.Queue[RecordFrame] = queue.Queue(maxsize=64)
        self.stop_event = threading.Event()
        self._stop_lock = threading.Lock()
        self.frames_written = 0
        self.dropped_blocks = 0
        self.error: str | None = None
        self._stopped = False
        self._checkpoint: dict[str, np.ndarray] | None = None
        self.track_names: tuple[str, ...] = (
            "primary",
            "reference",
            "aligned_primary",
            "estimated_noise",
            "processed",
            "removed",
        )
        if allow_mode_switch or self.metadata.get("mode") in ("spatial-reference", "full-sni"):
            self.track_names += ("processed_reference",)
        if allow_mode_switch or self.metadata.get("mode") == "full-sni":
            self.track_names += ("adaptive_output",)
        self.track_names += ("synchronized_primary", "synchronized_reference")
        self._sum_squares = {name: 0.0 for name in self.track_names}
        self._peaks = {name: 0.0 for name in self._sum_squares}
        self._clipped = {name: 0 for name in self._sum_squares}
        self.first_input_adc_time: float | None = None
        self.last_input_adc_time: float | None = None
        self._timestamps_file = (directory / "timestamps.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._timestamps = csv.writer(self._timestamps_file)
        self._timestamps.writerow(("recorded_sample_index", "input_adc_time_s", "callback_time_s"))
        self._files = {
            name: sf.SoundFile(
                directory / f"{name}.wav",
                mode="w",
                samplerate=sample_rate,
                channels=1,
                subtype="FLOAT",
            )
            for name in self.track_names
        }
        self.thread = threading.Thread(target=self._run, name="sni-recorder", daemon=True)
        self.thread.start()

    def set_checkpoint(self, checkpoint: dict[str, np.ndarray]) -> None:
        """Keep a copied engine state until the recorder closes on user request."""
        if self._checkpoint is not None:
            raise RuntimeError("Recording checkpoint already set")
        self._checkpoint = {key: value.copy() for key, value in checkpoint.items()}

    def submit(self, frame: RecordFrame) -> None:
        if self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            self.dropped_blocks += 1

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set() or not self.queue.empty():
                try:
                    frame = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                tracks = {
                    "primary": frame.primary,
                    "reference": frame.reference,
                    "aligned_primary": frame.aligned_primary,
                    "estimated_noise": frame.estimated_noise,
                    "processed": frame.output,
                    "removed": frame.removed,
                    "processed_reference": frame.processed_reference,
                    "adaptive_output": frame.adaptive_output,
                    "synchronized_primary": (
                        frame.synchronized_primary
                        if frame.synchronized_primary.size
                        else frame.primary
                    ),
                    "synchronized_reference": (
                        frame.synchronized_reference
                        if frame.synchronized_reference.size
                        else frame.reference
                    ),
                }
                for name in self.track_names:
                    samples = tracks[name]
                    if name in ("processed_reference", "adaptive_output") and not samples.size:
                        samples = np.zeros_like(frame.primary)
                    if samples.shape != frame.primary.shape or not np.all(np.isfinite(samples)):
                        raise ValueError(f"Invalid recording block: {name}")
                    self._files[name].write(samples)
                    values = samples.astype(np.float64)
                    self._sum_squares[name] += float(np.dot(values, values))
                    self._peaks[name] = max(self._peaks[name], float(np.max(np.abs(values))))
                    self._clipped[name] += int(np.count_nonzero(np.abs(values) >= 1))
                self._timestamps.writerow(
                    (self.frames_written, frame.input_adc_time, frame.callback_time)
                )
                if frame.input_adc_time is not None:
                    if self.first_input_adc_time is None:
                        self.first_input_adc_time = frame.input_adc_time
                    self.last_input_adc_time = frame.input_adc_time
                self.frames_written += len(frame.primary)
        except (OSError, RuntimeError, ValueError) as exc:
            self.error = str(exc)
            log_event(
                logging.ERROR,
                "recording_failed",
                "Background recording failed",
                error_type=type(exc).__name__,
            )
            self.stop_event.set()

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
            self._finalize()

    def _finalize(self) -> None:
        self.stop_event.set()
        self.thread.join()
        for file in self._files.values():
            try:
                file.close()
            except (OSError, RuntimeError) as exc:
                self.error = self.error or f"Could not close audio track: {exc}"
        try:
            self._timestamps_file.close()
        except OSError as exc:
            self.error = self.error or f"Could not close timestamps: {exc}"
        ended_at = datetime.now(UTC)
        if self._checkpoint is not None:
            try:
                np.savez_compressed(
                    self.directory / "state.npz", **cast(Any, self._checkpoint)
                )
                self.metadata["checkpoint_file"] = "state.npz"
            except (OSError, ValueError) as exc:
                self.error = self.error or f"Could not save DSP state: {exc}"
        levels = {}
        for name in self._sum_squares:
            rms = (
                float(np.sqrt(self._sum_squares[name] / self.frames_written))
                if self.frames_written
                else 0.0
            )
            peak = self._peaks[name]
            levels[name] = {
                "rms_dbfs": float(20 * np.log10(rms)) if rms > 0 else None,
                "peak_dbfs": float(20 * np.log10(peak)) if peak > 0 else None,
                "clipped_samples": self._clipped[name],
            }
        try:
            (self.directory / "metrics.json").write_text(
                json.dumps({"recorded_samples": self.frames_written, "tracks": levels}, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            self.error = self.error or f"Could not save session metrics: {exc}"
        self.metadata.update(
            {
                "ended_utc": ended_at.isoformat(),
                "sample_rate": self.sample_rate,
                "frames_written": self.frames_written,
                "dropped_blocks": self.dropped_blocks,
                "recorded_duration_s": self.frames_written / self.sample_rate,
                "wall_duration_s": (ended_at - self._started_at).total_seconds(),
                "first_input_adc_time_s": self.first_input_adc_time,
                "last_input_adc_time_s": self.last_input_adc_time,
                "error": self.error,
            }
        )
        try:
            (self.directory / "metadata.json").write_text(
                json.dumps(self.metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError as exc:
            self.error = self.error or f"Could not save session metadata: {exc}"
