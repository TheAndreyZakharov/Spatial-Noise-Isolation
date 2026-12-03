# Python API

`SNIEngine` processes audio arrays in memory. It does not open devices. Live capture and recording are in `spatial_noise_isolation.audio`.

```python
import numpy as np
from spatial_noise_isolation import SNIConfig, SNIEngine

engine = SNIEngine(SNIConfig(mode="nlms", sample_rate=48_000))
primary = np.zeros(256, dtype=np.float32)
reference = np.zeros(256, dtype=np.float32)
output = engine.process(primary, reference)
```

`process(primary, reference)` accepts equal, nonempty, finite mono arrays sampled at the configured rate. It returns a new `float32` array of equal length, clipped to `[-1, 1]`. Inputs are not modified. The engine is stateful and not thread-safe; call it sequentially from one thread.

FDAF requires blocks exactly `block_size` long. Wiener, spectral subtraction, spatial reference, and full SNI require one `hop_size` per call and `block_size == hop_size`. Other modes accept arbitrary nonempty block lengths. `SNIEngine` expects already synchronized arrays and does not resample them; live `AudioWorker` handles timestamp alignment for separate input devices.

## Latency and state

`engine.latency_samples` reports algorithmic latency. Call `flush()` at end of finite input, concatenate the returned tail, then remove the leading latency while keeping the original output length. Call `reset()` before an independent stream. `configure(config)` rebuilds processing state and clears the calibration profile.

`get_state()`, `get_metrics()`, and `get_diagnostics()` expose processing state and timing. `get_filter_taps()`, `get_spectral_gain()`, and `get_last_*()` expose copies of available diagnostic arrays. Values in dBFS are digital levels, not dB SPL.

`export_checkpoint()` and `import_checkpoint()` save and restore numerical state at a block boundary. For spatial modes, load the same calibration profile before importing. Checkpoints contain no audio data and may not be compatible across algorithm versions.

## Calibration and live audio

Use `calibrate_voice(primary, reference, sample_rate)` with matching, clean voice-only recordings to create an `AcousticProfile`. Save/load profiles with `profile.save(path)` and `AcousticProfile.load(path)`. Spatial reference and full SNI require a profile compatible with sample rate and STFT settings.

`AudioWorker` captures two selected channels. By default, both channels come from `device`; pass `reference_device` to capture the reference from a second input device. Channel indices are zero-based and independent. Separate streams are timestamp-aligned and the reference is resampled to the primary clock. `input_lag_samples` adjusts the acoustic arrival offset. Local headphone monitoring is optional; external/virtual routing is disabled. Stop the worker to finalize a recording session.

## Errors

Invalid shapes, non-finite samples, incompatible settings, or incompatible profiles raise `ValueError`. Numerical failures raise `FloatingPointError`. After a processing error, reset the engine or create a new one before starting an independent stream.
