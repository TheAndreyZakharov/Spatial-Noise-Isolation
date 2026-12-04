<div align="center">

<img src="forreadme/app-icon.png" alt="Spatial Noise Isolation logo" width="300"/>

# Spatial Noise Isolation

**A local audio workbench for two microphones**

[![Русский](https://img.shields.io/badge/README_Language-Русский-blue)](README_RU.md)
[![English](https://img.shields.io/badge/README_Language-English-brightgreen)](README.md)

</div>

Spatial Noise Isolation (SNI) is a macOS desktop tool for experimenting with real-time background noise reduction. It takes speech from a close-talk microphone and uses a second microphone to observe the room. You can listen to the input and output, see what the filter removes, save all stages of a session, and rerun the same audio with different settings.

The desktop interface, command-line tools and importable Python library share the same signal processing engine. Capture, processing, playback and recording happen on the local machine.

## Equipment and microphone placement

| Photo | Equipment | Setup | Role |
| --- | --- | --- | --- |
| <img src="forreadme/688.png" alt="FIFINE K688" width="110"/> | **FIFINE K688** | Near the mouth, connected by XLR to the UMC22 | Primary input with the clearest copy of the voice |
| <img src="forreadme/22.png" alt="Behringer U-PHORIA UMC22" width="110"/> | **Behringer U-PHORIA UMC22** | USB audio interface connected to the Mac | Delivers the active K688 channel to SNI |
| <img src="forreadme/670.png" alt="FIFINE K670" width="110"/> | **FIFINE K670** | Farther from the speaker, connected directly by USB | Reference input that captures room sound, including some speech |
| <img src="forreadme/3.png" alt="UGREEN HiTune Max 3" width="110"/> | **UGREEN HiTune Max 3** | Selected as the output in SNI | Listen to one signal at a time without acoustic feedback from speakers |

```mermaid
flowchart TD
    Voice["Speaker"] --> Primary["FIFINE K688 near the mouth"]
    Voice -.->|Speech in the room| Reference["FIFINE K670 farther away"]
    Room["Room noise"] --> Reference
    Room -.-> Primary
    Primary -->|XLR| Interface["Behringer U-PHORIA UMC22"]
    Interface -->|USB| App["Mac running SNI"]
    Reference -->|USB| App
```

## Installation and launch

Use macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Download or clone this repository, then open a terminal in its root directory.

```bash
uv python install 3.12
uv sync --locked --extra desktop
source .venv/bin/activate
sni doctor
sni-desktop
```

uv creates the isolated `.venv` environment using the dependencies declared in `pyproject.toml` and pinned in `uv.lock`. With the environment ready, you can also use the command below from the repository root.

```bash
uv run --locked --extra desktop sni-desktop
```

Close the app window or press `Ctrl+C` in the launch terminal to stop. [commands.txt](commands.txt) has shortcuts for starting, diagnosing and stopping the app.

## First live session

1. Connect both microphones and allow microphone access for the launching app if macOS asks. Use **Refresh devices** after changing the connections.
2. In **K688 device**, select the UMC22. In **K670 device**, select the USB room mic. Start with channel 0 on each device and 48 kHz if both support it. Otherwise choose the available common rate, such as 44.1 kHz.
3. Leave **Mode** on **NLMS** for a first comparison, or select **Bypass** to establish the raw baseline. To hear the result, select a physical output in **Headphones** before starting capture.
4. Click **Start capture**, then speak close to each mic in turn. Check the corresponding trace in **Monitor**. If one channel stays flat, stop capture and verify its index and hardware gain.
5. Use **A/B** to compare the aligned primary input with the processed output. Adjust **Suppression strength** and listen for changes in both voice and background.
6. Select **Start recording** to save a session and **Stop recording** to finish it and open it in **Recordings**. Select **Stop capture** to stop audio capture.

| Control | Settings |
| --- | --- |
| **Devices, channels, sample rate, headphones** | Set before capture. Channel indices are zero-based. When two inputs come from one device, use different channels. |
| **Monitor source** | Choose processed output, either raw mic, aligned K688, estimated noise or the removed signal. The default output device setting leaves headphone monitoring off. |
| **A/B and level matching** | Switch between aligned K688 and processed audio and optionally match playback levels to make comparison easier. |
| **Mode, strength and input offset** | Adjust during capture. Mode changes crossfade across audio blocks. Offset changes take effect gradually. |

## Desktop walkthrough

### Monitor

**Waveforms** shows the two input signals, the processed output, the removed component and an overlay of both microphones. **Spectrograms** shows how the frequency content of the primary mic, room mic and output changes over time.

<p align="center"><img src="forreadme/monitor_wave.png" alt="Monitor waveforms and microphone overlay" width="600"/></p>
<p align="center"><img src="forreadme/monitor_spectro.png" alt="Live input and output spectrograms" width="600"/></p>

### Analysis

Compare input and output spectra, look for shared signal components with coherence and phase plots, and inspect correlation, the GCC-PHAT delay estimate and its history. These measurements help distinguish a plausible time offset from an estimate with low confidence.

<p align="center"><img src="forreadme/analys.png" alt="Spectra, correlation, coherence, phase and delay plots" width="600"/></p>

### DSP diagnostics

Inspect adaptive filter coefficients, their frequency response, the current spectral gain mask and block processing time. Some plots are available only in modes that expose the corresponding filter or mask.

<p align="center"><img src="forreadme/dsp_diag.png" alt="Filter, mask and processing time diagnostics" width="600"/></p>

### Devices & setup

See the detected devices, input and output channel counts and sample rate checks. Refresh the list, export a JSON device report or open the diagnostics log folder.

<p align="center"><img src="forreadme/devices.png" alt="Audio device list and diagnostic actions" width="600"/></p>

### Synchronization

Inspect normalized correlation, delay confidence, lag trends and residual offset after correction. Use **Reference input offset** to compensate for a consistent acoustic offset. A positive value delays the primary input, and a negative value delays the reference. A moving source can produce a lag trend similar to clock drift.

<p align="center"><img src="forreadme/synch.png" alt="Microphone synchronization and acoustic offset controls" width="600"/></p>

### DSP stages

Follow the signal through the aligned primary input, processed reference, estimated noise, adaptive output and final output. See stage waveforms or spectrograms of the processed reference and noise estimate. The processed reference and adaptive output are available in spatial modes.

<p align="center"><img src="forreadme/dsp_stages.png" alt="Intermediate waveforms in the processing pipeline" width="600"/></p>

### Recordings

Open a session directory and load a time range. Review the main, intermediate and input alignment tracks and switch between metadata, digital levels and recorded events. To play an excerpt, stop live capture and select a headphone output. Export the processed output, one mic, both microphones in a two-channel file or all available tracks as WAV or FLAC. Use WAV if the export exceeds FLAC's eight-channel limit.

<p align="center"><img src="forreadme/recordings.png" alt="Recorded session review, playback and audio export" width="600"/></p>

### Levels & stream

Check RMS and peak levels in dBFS, clipping, level history, the speech activity and noise estimates, input dropouts, output buffer underruns and overruns, and DSP timing. dBFS measures the digital signal relative to full scale. It takes a separate acoustic calibration to derive sound pressure levels in dB SPL.

<p align="center"><img src="forreadme/levels.png" alt="Digital levels, clipping and stream health" width="600"/></p>

### DSP settings

Stop capture to edit block size, FFT size, hop size, filter length, adaptation rate, regularization, leakage, reference gain and voice protection settings. Settings can be saved as JSON, loaded again or reset to defaults. The initial defaults include 256-sample blocks, a 1024-point FFT, a 256-sample hop and 80% suppression strength.

<p align="center"><img src="forreadme/dsp_settings.png" alt="Block, filter and voice protection settings" width="600"/></p>

### Benchmark

Choose a recorded session, a clean mono target, an excerpt and an optional voice profile. The clean target must cover the entire session with matching sample rate, sample count and alignment. The benchmark compares modes on the same excerpt using SNR and SI-SDR, and can export a JSON report, CSV table and PNG chart.

<p align="center"><img src="forreadme/benchmark.png" alt="Benchmark setup and comparison chart" width="600"/></p>

### Parameter sweep

Compare saved configurations, or select one parameter and try a list of values for it. Each variant starts with fresh processing state and uses the same excerpt and clean target. This helps compare suppression strength, adaptation rate or filter length without changing the recording.

<p align="center"><img src="forreadme/parameter.png" alt="Configuration comparison and parameter sweep" width="600"/></p>

## How audio processing works

```mermaid
flowchart TD
    A["Primary mic"] --> C["Clock alignment"]
    B["Room mic"] --> C
    C --> D["Acoustic offset"]
    D --> E["Processing mode"]
    F["Voice profile for spatial modes"] --> E
    E --> G["Charts and headphones"]
    E --> H["Recordings and logs"]
```

**Two kinds of timing.** The USB devices have separate clocks. SNI uses capture timestamps and resamples the room signal onto the primary clock to compensate for small rate differences. The manual acoustic offset addresses a different effect: sound reaches the two microphone positions at different times. The correlation plot helps inspect this offset.

**Adaptive noise cancellation.** If both microphones capture a common noise source, an adaptive filter can use the room signal to estimate that noise in the primary signal. Speech also reaches the room mic, so aggressive subtraction can remove part of the voice. Depending on the mode, the voice activity estimate can pause filter updates, reduce subtraction or prevent speech from affecting the noise estimate.

**What the graphs show.** A waveform shows amplitude over time. A spectrum describes the frequency content of a recent window, and a spectrogram shows a sequence of these frequency views. Coherence indicates where the signals are related by frequency. GCC-PHAT estimates delay by looking for a correlation peak with phase weighting.

### Processing modes

| Mode | What it does |
| --- | --- |
| `bypass` | Passes the primary input through as a baseline. |
| `manual-subtraction` | Subtracts a scaled room signal. Reference gain and suppression strength control the amount. |
| `lms` | Adapts the filter from the current error and the reference signal. |
| `nlms` | Normalizes the adaptation step by reference power. This is the default mode. |
| `leaky-nlms` | Applies a small decay to adaptive filter coefficients. |
| `fdaf` | Runs a block adaptive filter in the frequency domain. |
| `wiener` | Applies frequency gains based on a noise power estimate from the primary channel. |
| `spectral-subtraction` | Attenuates frequency bins using an estimate of background noise. |
| `spatial-reference` | Uses a calibrated voice profile to reduce voice leakage into the noise reference, then estimates shared noise. |
| `full-sni` | Combines calibrated spatial processing with a residual spectral filter. This mode is experimental. |

Spectral modes use overlapping windows and require `block_size == hop_size`. The FFT size must be divisible by the hop size, and the hop must be at most half the FFT size. Algorithmic delay depends on the mode and these settings. In particular, `full-sni` uses two STFT stages.

### Calibrate the voice profile

1. Keep both microphones in their working positions and capture a quiet voice-only sample with both channels active. Start with `bypass` and speak normally into the K688 while the K670 records the same speech from farther away.
2. Stop capture, set the excerpt's start and duration, and choose **Calibrate from recording**. Select the recorded session folder. The app estimates the voice transfer function and reports quality indicators such as coherence and delay confidence.
3. Use the resulting profile, or load an existing JSON profile with **Load profile**. Select `spatial-reference` or `full-sni` and start capture. The profile must match the sample rate and STFT settings. Desktop calibration uses a 1024-point FFT and a 256-sample hop. Recalibrate after changing microphone placement.

The voice detector uses level differences and signal characteristics such as periodicity. It estimates speech activity and has no speaker identification feature. Use monitoring and benchmarks to judge how much speech a mode preserves in your room.

## Recorded sessions and experiments

| Session data | What it contains |
| --- | --- |
| `primary.wav`, `reference.wav` | The two inputs delivered to live processing. With separate devices, the reference has already been resampled onto the primary clock. |
| `synchronized_primary.wav`, `synchronized_reference.wav` | The two tracks after the additional acoustic offset. |
| `processed.wav`, `aligned_primary.wav`, `estimated_noise.wav`, `removed.wav` | The processed output, the primary aligned to the output, the estimated noise and the removed component. |
| `processed_reference.wav`, `adaptive_output.wav` | Intermediate stage tracks when available. Recording can include zero-filled blocks for stages that the current mode does not use. |
| `configuration.json`, `metadata.json`, `metrics.json`, `timestamps.csv` | Processing settings, device and stream details, recorded parameter changes, digital level metrics and timing. |
| `calibration.json`, `state.npz` | The voice profile and numerical state when saved with the session. The state helps replay from the original processing state when compatible. |

```mermaid
flowchart TD
    A["Recorded session"] --> B["Listen and export audio"]
    A --> C["Replay with saved settings or new settings"]
    A --> D["Benchmark modes or sweep parameters"]
    E["Aligned clean reference"] --> D
    D --> F["JSON report, CSV results and PNG chart"]
```

Use **Recordings** or `sni export-audio` to export stored tracks. Use `sni replay` to run the recorded inputs through the engine again. Replay keeps the live timeline and can restore the checkpoint when you use the original settings. Changing the processing mode or suppression strength lets you compare another result. `sni process` separately processes already synchronized audio files and compensates for algorithmic delay in the exported output.

In quality reports, SNR measures signal quality against the clean target. SI-SDR evaluates distortion while accounting for an overall level difference. Compare results on the same excerpt and listen for speech damage. A second mic's room signal is a noise reference and cannot stand in for the clean speech target.

## Command-line reference

Run `sni --help` to list commands and `sni <command> --help` to see the options for a particular command. The examples below use paths relative to the repository root. Replace the device indices and filenames with your own.

| Command | Purpose |
| --- | --- |
| `sni devices` · `sni doctor` · `sni system` · `sni info` | List devices, check input and output support, or inspect the local runtime. `info` is an alias for `system`. |
| `sni monitor` | Open the same desktop interface as `sni-desktop`. |
| `sni run` · `sni record` | Process or record live audio without opening the desktop window. Use `--reference-device` for a second device and `--monitor-device` for optional local monitoring. |
| `sni calibrate` | Generate a voice profile from two clean voice tracks. |
| `sni drift` · `sni align` | Estimate apparent lag and clock drift from a fixed-source recording, then apply an explicit correction offline. |
| `sni process` | Process two synchronized mono files or select two channels from one multichannel file with `--input`. Optionally save JSON metrics and intermediate tracks. |
| `sni replay` · `sni export-audio` | Reprocess a recorded session or copy selected tracks to WAV or FLAC. |
| `sni benchmark` · `sni sweep` | Compare algorithms or configurations against aligned clean speech. Use the `reports` extra for export tools if you installed the package without the desktop extra. |
| `sni profiles list/import/export` · `sni configs list/import/export` | List, import or export local voice profiles and DSP configurations. |

### CLI examples

The first command records ten seconds to a new directory. The remaining examples demonstrate a separate clean voice recording in `voice-session/`, an experiment in `session/` and its aligned clean target in `clean.wav`.

```bash
sni record --device 2 --reference-device 4 --primary-channel 0 --reference-channel 0 --duration 10 --directory session
sni calibrate --primary voice-session/primary.wav --reference voice-session/reference.wav --output voice.json
sni replay --session session --mode nlms --strength 0.5 --output replay.wav
sni process --primary session/primary.wav --reference session/reference.wav --mode nlms --output processed.wav --report process.json
sni export-audio --session session --output microphones.flac --tracks primary reference --subtype PCM_24
sni drift --primary session/primary.wav --reference session/reference.wav --output drift.json
sni align --primary session/primary.wav --reference session/reference.wav --drift-report drift.json --directory aligned
sni benchmark --session session --clean clean.wav --output reports/benchmark.json
sni sweep --session session --clean clean.wav --parameter suppression_strength --values 0.2 0.5 0.8 --output reports/sweep.json
```

For the drift example, the session should contain a stationary source audible in both tracks. The report describes the residual trend in those files. Use a profile that matches the session when including calibrated modes in a benchmark.

## Python library

Use `SNIEngine` from your own Python program to process arrays. The engine works on synchronized samples in memory, while the separate live capture layer handles devices, buffering and recording.

```python
import numpy as np
from spatial_noise_isolation import SNIConfig, SNIEngine

engine = SNIEngine(SNIConfig(mode="nlms", sample_rate=48_000))
primary = np.zeros(256, dtype=np.float32)
reference = np.zeros_like(primary)
output = engine.process(primary, reference)
```

Supply equal-length mono arrays at the configured rate and call the engine sequentially to retain filter state between blocks. The output is a new Float32 array at the same length. For a finite signal in a mode with algorithmic delay, use `flush()` and account for `latency_samples`. The public API also exposes metrics, diagnostic arrays, calibration profiles and state checkpoints. [Python API](docs/API.md)

## Project files and local data

| Location | Contents |
| --- | --- |
| `src/spatial_noise_isolation/` | Shared processing engine, desktop interface and CLI. |
| `audio/`, `dsp/`, `analysis/` and `experiments/` within the Python package | Device capture and I/O, filters, live signal analysis and offline experiments. |
| `tests/` and `scripts/` | Automated tests, processing benchmarks and coverage utilities. |
| `docs/` and `forreadme/` | Technical notes and screenshots for these guides. |
| `~/Library/Application Support/SpatialNoiseIsolation/` | Default macOS directories for desktop recordings, profiles and configurations, and suggested report paths. |
| `logs/sni.jsonl` | Rotating runtime diagnostics in the repository when running from source. The **Open logs folder** action opens the active location. |
| `dist/` | Local build outputs. The installable `.whl` contains the Python library, CLI and desktop code. The `.tar.gz` is the source distribution. |

### Checks and builds

From the repository root with the development environment installed, run the following commands. `uv build` writes the wheel and source distribution to `dist/`. The desktop runs via `sni-desktop` as a Python application.

```bash
uv run --locked --extra desktop pytest -q
uv run --locked ruff check .
uv run --locked --extra desktop mypy src/spatial_noise_isolation
uv build
```

## Troubleshooting and limits

| Symptom | What to inspect |
| --- | --- |
| Device missing or capture cannot start | Check USB connections and macOS microphone permission. Run `sni doctor` and select a common rate for both devices. |
| One waveform is flat or clipped | Confirm the correct channel in **Monitor** and check the physical gain. The UMC22 may expose a second channel with no microphone signal. |
| Capture works but headphones are silent | Choose a physical output under **Headphones** before starting capture. Verify the selected monitor source and system volume. |
| Voice becomes faint or sounds altered | Compare with **A/B**, lower suppression strength, check room mic placement, and recalibrate for the spatial modes. |
| Dropouts, glitches or a stalled stream | Check **Levels & stream** and the log for input losses and output buffer problems. Verify both devices are still connected and try a compatible larger block size if needed. |

Results depend on how much of the same noise reaches both microphones, the amount of voice leakage into the room mic, and the hardware. End-to-end latency and long-session stability should be evaluated on the intended setup. The time shown in DSP diagnostics covers computation and excludes the time spent in device and audio buffers.

More short guides are available in the [docs](docs/) folder.
