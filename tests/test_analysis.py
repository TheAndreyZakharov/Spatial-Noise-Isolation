import numpy as np

from spatial_noise_isolation.analysis.snapshot import analyze_recent


def test_analysis_reports_known_delay_and_high_coherence() -> None:
    rng = np.random.default_rng(52)
    primary = rng.normal(0, 0.1, 4096)
    reference = np.pad(primary[:-12], (12, 0))
    result = analyze_recent(primary, reference, primary, 48_000)
    assert result.correlation_lags[np.argmax(result.correlation)] == -12
    assert abs(result.reference_lag_samples - 12) < 0.1
    assert result.delay_confidence > 2
    assert result.gcc_lags[np.argmax(np.abs(result.gcc_correlation))] == 12
    assert np.median(result.coherence) > 0.8
    assert result.frequencies_hz[-1] == 24_000
    assert result.primary_spectrum_dbfs.shape == result.output_spectrum_dbfs.shape
