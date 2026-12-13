import numpy as np
import pytest

import robotics_sim as sim


def test_range() -> None:
    for changed, distance in [(False, 8.9), (True, 5.7)]:
        t, origin, hits = next(sim.corridor(changed=changed))
        assert t == 0 and len(hits) == 181
        assert hits[90, 0] - origin[0] == pytest.approx(distance)


def test_physics() -> None:
    frames = list(sim.humanoid(lambda _: np.zeros(17), steps=3))
    assert len(frames) == 4 and frames[3].seconds > frames[0].seconds
    assert np.isfinite(frames[-1].segments).all()
    with pytest.raises(ValueError):
        list(sim.humanoid(lambda _: np.full(17, np.nan)))
