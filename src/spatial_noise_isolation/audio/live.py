"""Bounded live audio capture and off-callback DSP processing."""

import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import sounddevice as sd

from .. import SNIConfig, SNIEngine
from ..calibration import AcousticProfile
from ..config import Mode
from ..dsp.analysis import dbfs, peak_dbfs
from ..logging_setup import log_event
from ..switching import TRANSITION_BLOCKS, ModeSwitchProcessor
from ..synchronization import StreamingPairAligner
from ..system_info import system_report
from .monitor import MonitorRouter, MonitorSource
from .output import OutputSink
from .pairing import (
    IndependentInputPairer,
    InputClock,
    TimedAudioChunk,
)
from .recorder import SessionRecorder


@dataclass(slots=True)
class Frame:
    primary: np.ndarray
    reference: np.ndarray
    aligned_primary: np.ndarray
    output: np.ndarray
    removed: np.ndarray
    estimated_noise: np.ndarray
    primary_dbfs: float
    reference_dbfs: float
    output_dbfs: float
    processing_ms: float = 0.0
    filter_taps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    spectral_gain: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    input_adc_time: float | None = None
    callback_time: float | None = None
    primary_peak_dbfs: float = float("-inf")
    reference_peak_dbfs: float = float("-inf")
    output_peak_dbfs: float = float("-inf")
    speech_confidence: float = 0.0
    estimated_noise_dbfs: float = float("-inf")
    processed_reference: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    adaptive_output: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    synchronized_primary: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    synchronized_reference: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float32)
    )


@dataclass(slots=True)
class CaptureBuffer:
    samples: np.ndarray
    input_adc_time: float | None = None
    callback_time: float | None = None


class AudioWorker:
    def __init__(
        self,
        device: int,
        primary_channel: int,
        reference_channel: int,
        config: SNIConfig,
        output_devices: tuple[int, ...] = (),
        profile: AcousticProfile | None = None,
        monitor_device: int | None = None,
        monitor_source: MonitorSource = "processed",
        input_lag_samples: float = 0.0,
        reference_device: int | None = None,
    ):
        if device < 0 or primary_channel < 0 or reference_channel < 0:
            raise ValueError("Device and input channel indices must be nonnegative")
        if output_devices:
            raise ValueError("External audio routing is disabled; use the local monitor")
        if any(index < 0 for index in output_devices) or (
            monitor_device is not None and monitor_device < 0
        ):
            raise ValueError("Output device indices must be nonnegative")
        if monitor_device is not None and monitor_device in output_devices:
            raise ValueError("The virtual output and headphone monitor must use different devices")
        self.device = device
        self.reference_device = device if reference_device is None else reference_device
        if self.reference_device < 0:
            raise ValueError("Device and input channel indices must be nonnegative")
        if self.reference_device == device and primary_channel == reference_channel:
            raise ValueError("Primary and reference channels must be different")
        self.channels = (primary_channel, reference_channel)
        self.config = config
        StreamingPairAligner(input_lag_samples, config.sample_rate)
        self.input_lag_samples = float(input_lag_samples)
        self.profile = profile
        self.input_queue: queue.Queue[CaptureBuffer] = queue.Queue(maxsize=12)
        self.primary_chunk_queue: queue.Queue[TimedAudioChunk] = queue.Queue(maxsize=12)
        self.reference_chunk_queue: queue.Queue[TimedAudioChunk] = queue.Queue(maxsize=12)
        self.free_buffers: queue.Queue[CaptureBuffer] = queue.Queue(maxsize=16)
        for _ in range(16):
            self.free_buffers.put_nowait(
                CaptureBuffer(np.empty((config.block_size, 2), dtype=np.float32))
            )
        self.frames: queue.Queue[Frame] = queue.Queue(maxsize=12)
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.stream: sd.InputStream | None = None
        self.reference_stream: sd.InputStream | None = None
        self.error: str | None = None
        self.dropouts = 0
        self._processed_samples = 0
        self._health_log_time = time.monotonic()
        self.input_clocks: list[InputClock] = []
        self.outputs = [
            OutputSink(index, config.sample_rate, config.block_size)
            for index in dict.fromkeys(output_devices)
        ]
        self.monitor_output = (
            OutputSink(monitor_device, config.sample_rate, config.block_size)
            if monitor_device is not None
            else None
        )
        self.monitor_router = MonitorRouter(monitor_source)
        self._strength_lock = threading.Lock()
        self._pending_strength: float | None = None
        self._requested_strength = config.suppression_strength
        self._lag_lock = threading.Lock()
        self._pending_input_lag: float | None = None
        self._requested_input_lag = self.input_lag_samples
        self._mode_lock = threading.Lock()
        self._pending_mode: str | None = None
        self._mode_transition_active = False
        self._record_lock = threading.Lock()
        self.recorder: SessionRecorder | None = None
        self.recording_error: str | None = None
        self._recording_started = False

    def start(self) -> None:
        if self.config.mode in ("full-sni", "spatial-reference") and self.profile is None:
            raise ValueError("Spatial modes require a clean-voice calibration profile")
        if self.profile is not None and self.config.mode in ("spatial-reference", "full-sni"):
            SNIEngine(self.config).load_calibration(self.profile)

        def callback(indata: np.ndarray, frames: int, _time: object, status: object) -> None:
            if status:
                self.dropouts += 1
            if frames != self.config.block_size:
                self.dropouts += 1
                return
            try:
                captured = self.free_buffers.get_nowait()
            except queue.Empty:
                self.dropouts += 1
                return
            buffer = captured.samples
            buffer[:, 0] = indata[:, self.channels[0]]
            buffer[:, 1] = indata[:, self.channels[1]]
            adc_time = getattr(_time, "inputBufferAdcTime", None)
            callback_time = getattr(_time, "currentTime", None)
            captured.input_adc_time = float(adc_time) if adc_time is not None else None
            captured.callback_time = float(callback_time) if callback_time is not None else None
            try:
                self.input_queue.put_nowait(captured)
            except queue.Full:
                self.free_buffers.put_nowait(captured)
                self.dropouts += 1

        try:
            for output in self.outputs:
                output.start()
            if self.monitor_output is not None:
                self.monitor_output.start()
            if self.reference_device == self.device:
                self.stream = sd.InputStream(
                    device=self.device,
                    channels=max(self.channels) + 1,
                    samplerate=self.config.sample_rate,
                    blocksize=self.config.block_size,
                    dtype="float32",
                    callback=callback,
                )
                self.stream.start()
            else:
                self.stream = sd.InputStream(
                    device=self.device,
                    channels=self.channels[0] + 1,
                    samplerate=self.config.sample_rate,
                    blocksize=self.config.block_size,
                    dtype="float32",
                    callback=self._make_channel_callback(
                        self.channels[0], self.primary_chunk_queue
                    ),
                )
                self.reference_stream = sd.InputStream(
                    device=self.reference_device,
                    channels=self.channels[1] + 1,
                    samplerate=self.config.sample_rate,
                    blocksize=self.config.block_size,
                    dtype="float32",
                    callback=self._make_channel_callback(
                        self.channels[1], self.reference_chunk_queue
                    ),
                )
                self.reference_stream.start()
                self.stream.start()
        except (sd.PortAudioError, ValueError):
            if self.reference_stream is not None:
                self.reference_stream.close()
                self.reference_stream = None
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            for output in self.outputs:
                output.stop()
            if self.monitor_output is not None:
                self.monitor_output.stop()
            raise
        self.thread = threading.Thread(target=self._process, name="sni-dsp", daemon=True)
        self.thread.start()
        log_event(
            logging.INFO,
            "audio_started",
            "Audio streams started",
            device_index=self.device,
            reference_device_index=self.reference_device,
            primary_channel=self.channels[0],
            reference_channel=self.channels[1],
            sample_rate=self.config.sample_rate,
            block_size=self.config.block_size,
            mode=self.config.mode,
        )

    def _make_channel_callback(
        self, channel: int, destination: queue.Queue[TimedAudioChunk]
    ):
        clock = InputClock(self.config.sample_rate)
        self.input_clocks.append(clock)

        def callback(indata: np.ndarray, frames: int, timing: object, status: object) -> None:
            if status:
                self.dropouts += 1
            if frames != self.config.block_size or channel >= indata.shape[1]:
                self.dropouts += 1
                return
            stream_adc_time = getattr(timing, "inputBufferAdcTime", None)
            stream_callback_time = getattr(timing, "currentTime", None)
            callback_arrival_time = time.monotonic()
            adc_time = clock.timestamp(
                callback_arrival_time,
                stream_adc_time,
                stream_callback_time,
                frames,
            )
            chunk = TimedAudioChunk(
                indata[:, channel].astype(np.float32, copy=True),
                adc_time,
                callback_arrival_time,
            )
            try:
                destination.put_nowait(chunk)
            except queue.Full:
                self.dropouts += 1

        return callback

    def _next_independent_pair(
        self, pairer: IndependentInputPairer
    ) -> CaptureBuffer | None:
        while not self.stop_event.is_set():
            try:
                streams = (self.stream, self.reference_stream)
                if any(
                    stream is not None and not getattr(stream, "active", True)
                    for stream in streams
                ):
                    self.error = "Input audio stream became inactive"
                    self.stop_event.set()
                    return None
            except sd.PortAudioError as exc:
                self.error = f"Input audio stream failed: {exc}"
                self.stop_event.set()
                return None
            for source, consume in (
                (self.primary_chunk_queue, pairer.push_primary),
                (self.reference_chunk_queue, pairer.push_reference),
            ):
                try:
                    consume(source.get_nowait())
                except queue.Empty:
                    pass
            paired = pairer.pop()
            if paired is not None:
                try:
                    captured = self.free_buffers.get_nowait()
                except queue.Empty:
                    self.dropouts += 1
                    continue
                captured.samples[:] = paired.samples
                captured.input_adc_time = paired.input_adc_time
                captured.callback_time = paired.callback_time
                return captured
            if self.primary_chunk_queue.empty() and self.reference_chunk_queue.empty():
                try:
                    source = (
                        self.primary_chunk_queue
                        if pairer.primary.next_index <= pairer.reference.next_index
                        else self.reference_chunk_queue
                    )
                    chunk = source.get(timeout=0.02)
                    (
                        pairer.push_primary
                        if source is self.primary_chunk_queue
                        else pairer.push_reference
                    )(chunk)
                except queue.Empty:
                    pass
        return None

    def _process(self) -> None:
        try:
            initial_engine = SNIEngine(self.config)
            aligner = StreamingPairAligner(self.input_lag_samples, self.config.sample_rate)
            pairer = (
                IndependentInputPairer(self.config.sample_rate)
                if self.reference_device != self.device
                else None
            )
            if self.profile is not None and self.config.mode in ("spatial-reference", "full-sni"):
                initial_engine.load_calibration(self.profile)
            engine = ModeSwitchProcessor(initial_engine, self.profile)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            log_event(
                logging.ERROR, "dsp_failed", "DSP worker failed to initialize",
                error_type=type(exc).__name__,
                reason=str(exc),
            )
            self.stop_event.set()
            return
        while not self.stop_event.is_set():
            if pairer is not None:
                try:
                    captured = self._next_independent_pair(pairer)
                except Exception as exc:
                    self.error = f"Input pairing failed: {type(exc).__name__}: {exc}"
                    log_event(
                        logging.ERROR, "input_pairing_failed", "Input pairing stopped",
                        error_type=type(exc).__name__, reason=str(exc),
                    )
                    self.stop_event.set()
                    break
                self.dropouts += pairer.dropped_primary_blocks
                pairer.dropped_primary_blocks = 0
                if captured is None:
                    break
            else:
                try:
                    captured = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    captured = None
            if captured is None:
                if self.stop_event.is_set():
                    continue
                try:
                    streams = (self.stream, self.reference_stream)
                    if any(
                        stream is not None and not getattr(stream, "active", True)
                        for stream in streams
                    ):
                        self.error = "Input audio stream became inactive"
                        self.stop_event.set()
                except sd.PortAudioError as exc:
                    self.error = f"Input audio stream failed: {exc}"
                    self.stop_event.set()
                continue
            try:
                for sink in (
                    *self.outputs,
                    *([self.monitor_output] if self.monitor_output else []),
                ):
                    if sink.stream is not None and not sink.stream.active:
                        raise RuntimeError(f"Output audio stream {sink.device} became inactive")
                pair = captured.samples
                primary = pair[:, 0]
                reference = pair[:, 1]
                with self._record_lock:
                    recording_for_block = self.recorder
                    if recording_for_block is not None and not self._recording_started:
                        checkpoint = engine.export_checkpoint()
                        checkpoint.update(aligner.export_checkpoint())
                        recording_for_block.set_checkpoint(checkpoint)
                        recording_for_block.metadata["capture_sample_index_at_start"] = (
                            engine.get_state().processed_samples
                        )
                        recording_for_block.metadata["dsp_sample_index_at_start"] = (
                            engine.current.get_state().processed_samples
                        )
                        self._recording_started = True
                with self._strength_lock:
                    pending_strength = self._pending_strength
                    self._pending_strength = None
                with self._lag_lock:
                    pending_lag = self._pending_input_lag
                    self._pending_input_lag = None
                applied_mode = None
                with self._mode_lock:
                    if self._pending_mode is not None and not engine.transition_active:
                        requested = cast(Mode, self._pending_mode)
                        self._pending_mode = None
                        if engine.switch_mode(requested):
                            applied_mode = requested
                            self.config = engine.config
                    self._mode_transition_active = engine.transition_active
                if applied_mode is not None:
                    log_event(
                        logging.INFO,
                        "mode_transition_started",
                        "DSP mode transition started",
                        mode_to=applied_mode,
                        transition_blocks=TRANSITION_BLOCKS,
                    )
                    with self._record_lock:
                        if recording_for_block is not None and self.recorder is recording_for_block:
                            mode_events = recording_for_block.metadata.setdefault(
                                "mode_events", []
                            )
                            if isinstance(mode_events, list):
                                mode_events.append({
                                    "sample_index": (
                                        engine.get_state().processed_samples
                                        - cast(
                                            int,
                                            recording_for_block.metadata[
                                                "capture_sample_index_at_start"
                                            ],
                                        )
                                    ),
                                    "mode": applied_mode,
                                    "latency_samples": engine.latency_samples,
                                })
                if pending_lag is not None:
                    aligner.set_lag(pending_lag, transition_samples=self.config.block_size * 4)
                    self.input_lag_samples = pending_lag
                    with self._record_lock:
                        if recording_for_block is not None and self.recorder is recording_for_block:
                            lag_events = recording_for_block.metadata.setdefault(
                                "input_lag_events", []
                            )
                            if isinstance(lag_events, list):
                                lag_events.append(
                                    {
                                        "sample_index": (
                                            engine.get_state().processed_samples
                                            - cast(
                                                int,
                                                recording_for_block.metadata[
                                                    "capture_sample_index_at_start"
                                                ],
                                            )
                                        ),
                                        "input_lag_samples": pending_lag,
                                    }
                                )
                if pending_strength is not None:
                    engine.set_suppression_strength(pending_strength)
                    with self._record_lock:
                        if recording_for_block is not None and self.recorder is recording_for_block:
                            events = recording_for_block.metadata.setdefault("parameter_events", [])
                            if isinstance(events, list):
                                events.append(
                                    {
                                        "sample_index": (
                                            engine.get_state().processed_samples
                                            - cast(
                                                int,
                                                recording_for_block.metadata[
                                                    "capture_sample_index_at_start"
                                                ],
                                            )
                                        ),
                                        "suppression_strength": pending_strength,
                                    }
                                )
                synchronized_primary, synchronized_reference = aligner.process(primary, reference)
                transition_active_before_process = engine.transition_active
                output = engine.process(synchronized_primary, synchronized_reference)
                if transition_active_before_process and not engine.transition_active:
                    log_event(
                        logging.INFO,
                        "mode_transition_completed",
                        "DSP mode transition completed",
                        mode_to=applied_mode,
                    )
                with self._mode_lock:
                    self._mode_transition_active = engine.transition_active
                for sink in self.outputs:
                    sink.submit(output)
                state = engine.get_state()
                frame = Frame(
                    primary.copy(),
                    reference.copy(),
                    engine.get_last_aligned_primary(),
                    output,
                    engine.get_last_removed(),
                    engine.get_last_estimated_noise().astype(np.float32),
                    dbfs(primary),
                    dbfs(reference),
                    state.output_dbfs,
                    engine.last_block_ms,
                    engine.get_filter_taps(),
                    engine.get_spectral_gain(),
                    captured.input_adc_time,
                    captured.callback_time,
                    peak_dbfs(primary),
                    peak_dbfs(reference),
                    peak_dbfs(output),
                    state.speech_confidence,
                    state.estimated_noise_dbfs,
                    engine.get_last_processed_reference(),
                    engine.get_last_adaptive_output(),
                    synchronized_primary.astype(np.float32),
                    synchronized_reference.astype(np.float32),
                )
                if self.monitor_output is not None:
                    self.monitor_output.submit(self.monitor_router.process(frame))
                with self._record_lock:
                    if recording_for_block is not None and self.recorder is recording_for_block:
                        recording_for_block.submit(frame)
                    self._processed_samples = state.processed_samples
                now = time.monotonic()
                if now - self._health_log_time >= 10:
                    recorder = self.recorder
                    log_event(
                        logging.INFO,
                        "capture_health",
                        "Live capture health snapshot",
                        elapsed_seconds=now - self._health_log_time,
                        processed_samples=state.processed_samples,
                        capture_dropouts=self.dropouts,
                        input_clock_corrections=sum(
                            clock.corrections for clock in self.input_clocks
                        ),
                        dsp_queue_depth=self.frames.qsize(),
                        callback_queue_depth=(
                            self.primary_chunk_queue.qsize()
                            + self.reference_chunk_queue.qsize()
                            if pairer is not None
                            else self.input_queue.qsize()
                        ),
                        recorder_queue_depth=recorder.queue.qsize() if recorder else 0,
                        recorder_dropped_blocks=recorder.dropped_blocks if recorder else 0,
                        monitor_buffer_ms=(
                            self.monitor_output.buffered_ms if self.monitor_output else 0.0
                        ),
                    )
                    self._health_log_time = now
                try:
                    self.frames.put_nowait(frame)
                except queue.Full:
                    # The GUI may drain the queue between Full and get_nowait.
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.frames.put_nowait(frame)
                    except queue.Full:
                        pass
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                log_event(
                    logging.ERROR,
                    "dsp_failed",
                    "DSP worker stopped after an error",
                    error_type=type(exc).__name__,
                    reason=str(exc),
                )
                self.stop_event.set()
            finally:
                self.free_buffers.put_nowait(captured)

    def stop(self) -> None:
        self.stop_event.set()
        if self.reference_stream is not None:
            try:
                self.reference_stream.stop()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Reference input stream stop: {exc}"
            try:
                self.reference_stream.close()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Reference input stream close: {exc}"
            self.reference_stream = None
        if self.stream is not None:
            try:
                self.stream.stop()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Input stream stop: {exc}"
            try:
                self.stream.close()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Input stream close: {exc}"
            self.stream = None
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        for output in self.outputs:
            try:
                output.stop()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Output stream stop: {exc}"
        if self.monitor_output is not None:
            try:
                self.monitor_output.stop()
            except sd.PortAudioError as exc:
                self.error = self.error or f"Monitor stream stop: {exc}"
        self.stop_recording()
        log_event(
            logging.INFO,
            "audio_stopped",
            "Audio streams stopped",
            capture_dropouts=self.dropouts,
            output_underflows=self.output_underflows,
            output_overflows=self.output_overflows,
        )

    @property
    def output_underflows(self) -> int:
        sinks = [*self.outputs, *([self.monitor_output] if self.monitor_output else [])]
        return sum(output.underflows for output in sinks)

    @property
    def output_overflows(self) -> int:
        sinks = [*self.outputs, *([self.monitor_output] if self.monitor_output else [])]
        return sum(output.overflows for output in sinks)

    @property
    def output_clock_corrections(self) -> dict[int, float]:
        sinks = [*self.outputs, *([self.monitor_output] if self.monitor_output else [])]
        return {sink.device: sink.correction_ppm for sink in sinks}

    @property
    def output_buffer_ms(self) -> dict[int, float]:
        sinks = [*self.outputs, *([self.monitor_output] if self.monitor_output else [])]
        return {sink.device: sink.buffered_ms for sink in sinks}

    def select_monitor_source(self, source: MonitorSource) -> None:
        self.monitor_router.select(source)

    def set_monitor_level_matching(self, enabled: bool) -> None:
        self.monitor_router.set_level_matching(enabled)

    def set_suppression_strength(self, strength: float) -> None:
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("suppression_strength must be finite and in [0, 1]")
        with self._strength_lock:
            self._pending_strength = float(strength)
            self._requested_strength = float(strength)

    def set_mode(self, mode: str) -> None:
        """Queue a validated mode change for the next available block boundary."""
        requested = cast(Mode, mode)
        self.config.updated(mode=requested)
        if mode in ("spatial-reference", "full-sni"):
            if self.profile is None:
                raise ValueError("Spatial modes require a clean-voice calibration profile")
            SNIEngine(self.config.updated(mode=requested)).load_calibration(self.profile)
        with self._mode_lock:
            self._pending_mode = mode if mode != self.config.mode else None
        log_event(
            logging.INFO,
            "mode_requested",
            "Processing mode change requested",
            mode_from=self.config.mode,
            mode_to=mode,
        )

    def set_input_lag_samples(self, reference_lag_samples: float) -> None:
        """Request a smooth manual lag change at the next DSP block boundary."""
        if not np.isfinite(reference_lag_samples) or (
            abs(reference_lag_samples) > self.config.sample_rate * 0.03
        ):
            raise ValueError("Input lag must be finite and within ±30 ms")
        with self._lag_lock:
            self._pending_input_lag = float(reference_lag_samples)
            self._requested_input_lag = float(reference_lag_samples)

    def start_recording(self, directory: Path) -> None:
        with self._record_lock:
            if self.recorder is not None:
                raise RuntimeError("Recording already active")
            with self._mode_lock:
                if self._pending_mode is not None or self._mode_transition_active:
                    raise RuntimeError("Wait for the mode change to finish before recording")
            self.recording_error = None
            configuration = asdict(self.config)
            self._recording_started = False
            latency_samples = SNIEngine(self.config).latency_samples
            self.recorder = SessionRecorder(
                directory,
                self.config.sample_rate,
                {
                    "input_device_index": self.device,
                    "reference_device_index": self.reference_device,
                    "primary_channel": self.channels[0],
                    "reference_channel": self.channels[1],
                    "mode": self.config.mode,
                    "block_size": self.config.block_size,
                    "latency_samples": latency_samples,
                    "input_lag_samples": self.input_lag_samples,
                    "requested_input_lag_at_start": self._requested_input_lag,
                    "primary_alignment_delay_samples": max(self.input_lag_samples, 0.0),
                    "reference_alignment_delay_samples": max(-self.input_lag_samples, 0.0),
                    "total_primary_latency_samples": (
                        latency_samples + max(self.input_lag_samples, 0.0)
                    ),
                    "processed_reference_latency_samples": (
                        self.config.fft_size - self.config.hop_size
                        if self.config.mode in ("spatial-reference", "full-sni")
                        else None
                    ),
                    "adaptive_output_latency_samples": (
                        self.config.fft_size - self.config.hop_size
                        if self.config.mode in ("spatial-reference", "full-sni")
                        else None
                    ),
                    "virtual_output_devices": [sink.device for sink in self.outputs],
                    "monitor_device": (
                        self.monitor_output.device if self.monitor_output is not None else None
                    ),
                    "system": system_report(),
                    "capture_sample_index_at_start": self._processed_samples,
                    "requested_strength_at_start": self._requested_strength,
                    "mode_switching_enabled": True,
                    "mode_transition_blocks": TRANSITION_BLOCKS,
                    "optional_stage_tracks_zero_when_unavailable": True,
                },
                configuration=configuration,
                allow_mode_switch=True,
            )
            if self.profile is not None:
                try:
                    self.profile.save(directory / "calibration.json")
                except (OSError, ValueError):
                    self.recorder.stop()
                    self.recorder = None
                    raise
        log_event(
            logging.INFO,
            "recording_started",
            "Local recording started",
            mode=self.config.mode,
            sample_rate=self.config.sample_rate,
        )

    def stop_recording(self) -> Path | None:
        with self._record_lock:
            recorder = self.recorder
            self.recorder = None
            self._recording_started = False
        if recorder is None:
            return None
        recorder.metadata["capture_dropouts"] = self.dropouts
        recorder.metadata["output_underflows"] = self.output_underflows
        recorder.metadata["output_overflows"] = self.output_overflows
        recorder.metadata["output_clock_corrections_ppm"] = self.output_clock_corrections
        recorder.metadata["output_buffer_ms"] = self.output_buffer_ms
        recorder.stop()
        self.recording_error = recorder.error
        log_event(
            logging.INFO if recorder.error is None else logging.ERROR,
            "recording_stopped",
            "Local recording stopped",
            recorder_dropped_blocks=recorder.dropped_blocks,
            reason=recorder.error,
        )
        return recorder.directory
