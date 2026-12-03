import numpy as np
import pytest

from spatial_noise_isolation.audio.live import Frame
from spatial_noise_isolation.audio.monitor import MonitorRouter


def test_monitor_selects_tracks_and_crossfades() -> None:
    zeros = np.zeros(8, dtype=np.float32)
    ones = np.ones(8, dtype=np.float32)
    frame = Frame(ones, zeros, ones, zeros, ones, zeros, 0, 0, 0)
    router = MonitorRouter()
    np.testing.assert_array_equal(router.process(frame), zeros)
    router.select("removed")
    transition = router.process(frame)
    assert transition[0] == 0
    assert transition[-1] == 1
    np.testing.assert_array_equal(router.process(frame), ones)
    with pytest.raises(ValueError):
        router.select("unknown")  # type: ignore[arg-type]


def test_optional_level_matching_only_changes_headphone_route() -> None:
    primary = np.full(256, 0.2, dtype=np.float32)
    processed = np.full(256, 0.1, dtype=np.float32)
    silence = np.zeros(256, dtype=np.float32)
    frame = Frame(primary, silence, primary, processed, silence, silence, 0, 0, 0)
    router = MonitorRouter()
    np.testing.assert_allclose(router.process(frame), 0.1)
    router.set_level_matching(True)
    for _ in range(60):
        headphone = router.process(frame)
    np.testing.assert_allclose(headphone, 0.2, atol=2e-4)
    np.testing.assert_allclose(frame.output, 0.1)
