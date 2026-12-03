import numpy as np

from spatial_noise_isolation.dsp.fdaf import PartitionedFDAF


def test_fdaf_adapts_to_known_causal_fir() -> None:
    rng = np.random.default_rng(60)
    reference = rng.normal(0, 0.1, 256 * 200)
    primary = np.convolve(reference, [0.65, -0.2, 0.1])[: len(reference)]
    processor = PartitionedFDAF(256, 512, rate=0.8, epsilon=1e-6)
    output = np.concatenate(
        [
            processor.process(
                primary[i : i + 256], reference[i : i + 256], update=True, strength=1
            ).output
            for i in range(0, len(primary), 256)
        ]
    )
    assert np.sqrt(np.mean(output[-8192:] ** 2)) < 0.2 * np.sqrt(np.mean(primary[-8192:] ** 2))
