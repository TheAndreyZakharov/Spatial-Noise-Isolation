import numpy as np
import pytest

from spatial_noise_isolation import SNIConfig, SNIEngine
from spatial_noise_isolation.switching import ModeSwitchProcessor


def test_mode_switch_crossfades_causal_blocks_and_preserves_global_sample_count() -> None:
    config = SNIConfig(mode="bypass", suppression_strength=1, voice_protection=False)
    processor = ModeSwitchProcessor(SNIEngine(config))
    block = np.full(config.block_size, 0.2, dtype=np.float32)
    np.testing.assert_array_equal(processor.process(block, block), block)
    assert processor.switch_mode("manual-subtraction")
    with pytest.raises(RuntimeError, match="transition"):
        processor.export_checkpoint()
    for step, expected in enumerate((0.15, 0.1, 0.05, 0.0), 1):
        output = processor.process(block, block)
        np.testing.assert_allclose(output, expected, atol=1e-7)
        np.testing.assert_allclose(processor.get_last_aligned_primary() - output,
                                   processor.get_last_removed(), atol=1e-7)
        assert processor.get_state().processed_samples == (step + 1) * config.block_size
    assert not processor.transition_active
    assert processor.export_checkpoint()
    np.testing.assert_allclose(processor.process(block, block), 0, atol=1e-7)


def test_spatial_switch_requires_compatible_calibration() -> None:
    processor = ModeSwitchProcessor(SNIEngine(SNIConfig()))
    with pytest.raises(ValueError, match="profile"):
        processor.switch_mode("full-sni")
    assert processor.config.mode == "nlms"
