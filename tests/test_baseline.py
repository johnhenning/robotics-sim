import numpy as np
import pytest

import robotics_sim as sim


def test_range() -> None:
    baseline = next(sim.corridor())
    changed = next(sim.corridor(changed=True))
    np.testing.assert_array_equal(baseline[1], changed[1])
    for (t, origin, hits), distance in ((baseline, 8.9), (changed, 5.7)):
        assert t == 0 and len(hits) == 181
        assert hits[90, 0] - origin[0] == pytest.approx(distance)
        np.testing.assert_allclose(hits[90], [distance, 0, 0.6])


def test_physics() -> None:
    frames = list(sim.humanoid(lambda _: np.zeros(17), steps=3))
    assert len(frames) == 4 and frames[0].seconds == 0
    assert frames[3].seconds > frames[2].seconds > frames[0].seconds
    assert np.isfinite(frames[-1].segments).all()
    assert not np.array_equal(frames[0].segments, frames[-1].segments)
    assert not any(frame.done for frame in frames)
    with pytest.raises(ValueError, match="Invalid humanoid action"):
        list(sim.humanoid(lambda _: np.full(17, np.nan)))
