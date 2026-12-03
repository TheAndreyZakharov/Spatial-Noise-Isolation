# Implementation status

## Implemented

- Isolated `uv` environment, installable package, CLI, and Python streaming API.
- Streaming DSP modes: bypass, subtraction, LMS/NLMS/FDAF, Wiener, spectral subtraction, spatial reference, and experimental `full-sni`.
- Live capture from one multi-channel device or two independent devices, timestamp alignment, local headphone monitoring, recording, session replay, and WAV/FLAC export.
- PySide6 monitor with live waveforms, spectrograms, levels, synchronization diagnostics, DSP stages, saved-session review, benchmark, and parameter sweep views.
- Voice calibration profiles with basic signal-quality warnings. Voice protection is a conservative heuristic and does not identify the speaker.
- The default speech-protection threshold is 2 dB. Synthetic syllabic speech tests cover moderate and strong stationary noise; real speech performance still needs evaluation.
- Bounded recording queues and single-pass, thread-safe session finalization; errors closing tracks or writing metrics are returned in the session error state when metadata can still be saved.
- Runtime diagnostics report Python, OS, architecture, and package version without querying Git.
- Synthetic/integration test suite, linting, type checking, and local package builds.

## Known limits before calling the full specification complete

- Independent-stream clock-rate correction uses PortAudio timestamps and linear resampling; real-device timestamp stability still needs evaluation. Acoustic arrival lag remains a separate manual setting.
- The desktop uses a fixed dark theme and does not save a custom window layout.
- `full-sni` and voice protection have synthetic coverage, but their acoustic quality has not been established with real speech and room noise.
- Analysis and secondary graph views refresh below the specification's 30–60 FPS target; live waveform refresh is approximately 30 FPS.
- End-to-end monitoring latency has not been measured on the target hardware.

## Hardware evaluation remaining

- Confirm the physical microphone names and channel mapping against recorded samples on the target Mac.
- Evaluate calibration, speech preservation, and `full-sni` with the user's real recordings; `full-sni` remains experimental.
- Repeat sustained live recording and monitoring; the latest approximately 5-minute capture ended with 12 input dropouts, 257 output underflows, and 17 output overflows, so the zero-dropout target is not yet established.

## Latest local checks

- `pytest -q`: 183 passed.
- `ruff check .`: passed.
- `mypy src/spatial_noise_isolation`: passed.
- The wheel and source distribution were rebuilt locally with `uv build --no-build-isolation`; the wheel contains the application icon and current desktop code.
- Synthetic timing run: 2,000 measured blocks per mode after 100 warm-up blocks. p95 DSP time stayed below 1.3 ms against a 5.33 ms block duration; one spatial-reference timing spike reached 30.3 ms. This is CPU-only timing, not a live-device dropout or latency test.

These checks establish software behavior under tests; they do not establish suppression quality on real microphones.
