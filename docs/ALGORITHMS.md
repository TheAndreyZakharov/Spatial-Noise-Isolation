# Processing notes

SNI processes synchronized mono channels: `primary` is the K688 near the user and `reference` is the K670 in the room. Samples use float full scale `[-1, 1]`. Levels reported as dBFS are digital levels, not calibrated sound pressure (dB SPL).

## Modes

- **LMS/NLMS/FDAF:** estimate correlated noise from the reference and subtract a controlled portion from the primary. Adaptation is paused when the speech-preservation heuristic detects likely speech.
- **Wiener/spectral subtraction:** estimate background power during frames classified as non-speech and apply a bounded frequency mask.
- **Spatial reference:** use a voice calibration profile to reduce the user's voice leaking into the reference, then adaptively cancel correlated noise.
- **Full SNI:** combine spatial reference processing with residual spectral filtering. It is experimental and requires a calibration profile.

The voice detector uses relative level, periodicity, and spectral flatness. Its default near-primary threshold is 2 dB to protect speech under moderate noise while avoiding protection on equal-level stationary noise. Confidence is a heuristic, not a speech probability or speaker identity; tonal noise may also trigger it. No algorithm can promise speech preservation or noise reduction for every acoustic scene; compare against a clean aligned reference using the benchmark tools.

## Calibration and timing

Create a profile from clean voice recorded simultaneously by both microphones. Calibration estimates the reference-to-primary transfer function, spectral coherence, and relative lag. Contaminated calibration audio can encode unwanted noise as voice; profile warnings are diagnostic, not proof of quality.

Live input alignment accepts an explicit user-set lag and ramps changes at block boundaries. It does not automatically follow an acoustic peak. `sni drift` estimates an observed lag trend from a stationary shared source; source movement can produce a similar trend. `sni align` applies an explicitly selected offline correction and trims unsupported edges.

STFT modes add algorithmic latency, exposed as `latency_samples`. Full SNI uses two STFT stages; spatial reference uses one. Live capture copies samples into bounded preallocated buffers; DSP and recording run off the audio callback. Overload increments dropout counters. Headphone monitoring uses a bounded buffer with gradual rate correction. Python and PortAudio do not guarantee hard real-time behavior.
