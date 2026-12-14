import numpy as np
import pytest

from robotics_sim.crossing import PRIOR, Crossing


def test_feedback_and_sensor_boundary() -> None:
    a = Crossing(changed=True, crossing=True, seed=9)
    b = Crossing(changed=True, crossing=True, seed=9)
    np.testing.assert_array_equal(a.sense().local_xy, b.sense().local_xy)
    for _ in range(30):
        a.advance(1, 0)
        b.advance(0, 0)
    obs = a.sense()
    assert obs.tick == 30 and obs.local_xy.shape == (361, 2)
    assert a.reference().cart[0] > b.reference().cart[0] + 0.8
    assert np.linalg.norm(a.reference().cart[1]) < 0.01
    assert b.reference().actor is not None
    assert not hasattr(obs, "cart") and not hasattr(obs, "actor")
    with pytest.raises(ValueError):
        a.advance(1.2, 1.2)
    with pytest.raises(ValueError):
        a.advance(float("nan"), 0)


@pytest.mark.parametrize("changed", [True, False])
def test_contact_is_measured(changed: bool) -> None:
    env = Crossing(changed=changed, crossing=False, seed=41)
    assert (env.reference().box != PRIOR) == changed
    assert env.reference().actor is None
    for _ in range(180):
        env.advance(1, 0)
    assert env.reference().contact == changed
    assert (env.reference().cart[0] < 6) == changed
