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


def test_sensor_impairments() -> None:
    full = Crossing(changed=True, crossing=True, seed=42)
    a = Crossing(changed=True, crossing=True, seed=42, dropout=0.5)
    b = Crossing(changed=True, crossing=True, seed=42, dropout=0.5)
    for _ in range(3):
        scan, partial, repeat = full.sense(), a.sense(), b.sense()
        assert 0 < len(partial.local_xy) < len(scan.local_xy)
        assert set(map(tuple, partial.local_xy)) <= set(map(tuple, scan.local_xy))
        np.testing.assert_array_equal(partial.local_xy, repeat.local_xy)
        np.testing.assert_array_equal(scan.delta, partial.delta)
        for env in (full, a, b):
            env.advance(0.5, 0)
    failed = Crossing(changed=True, crossing=False, seed=0, dropout=1, odom_noise=0)
    failed.advance(0, 0)
    obs = failed.sense()
    assert obs.local_xy.shape == (0, 2)
    np.testing.assert_array_equal(obs.delta, [0, 0])


@pytest.mark.parametrize("value", [-0.01, 1.01, float("inf"), float("nan")])
def test_invalid_noise(value: float) -> None:
    with pytest.raises(ValueError):
        Crossing(changed=True, crossing=True, seed=42, range_noise=value)
    with pytest.raises(ValueError):
        Crossing(changed=True, crossing=True, seed=42, odom_noise=value)
    with pytest.raises(ValueError):
        Crossing(changed=True, crossing=True, seed=42, dropout=value)


def test_edit_geometry() -> None:
    env = Crossing(changed=True, crossing=True, seed=42, range_noise=0)
    env.set_actor(False)
    env.set_box(None)
    assert env.reference().actor is None
    assert env.reference().box is None
    assert env.sense().local_xy[180, 0] == pytest.approx(9.1)
    env.set_box((2, 0))
    assert env.reference().clearance == pytest.approx(0.36)
    assert env.sense().local_xy[180, 0] == pytest.approx(0.6)
    for _ in range(30):
        env.advance(1, 0)
    assert env.reference().contact
    env.set_box(None)
    env.set_actor(True)
    assert env.sense().tick == 30
    assert env.reference().actor == pytest.approx((3.75, -1.27))
    assert env.reference().contact


def test_refuse_overlapping_edits() -> None:
    env = Crossing(changed=False, crossing=True, seed=42)
    previous = env.reference()
    for box in [(float("nan"), 0), (1, 0), (6, 2.1), (3.75, 1)]:
        with pytest.raises(ValueError):
            env.set_box(box)
        assert env.reference() == previous
    env.set_actor(False)
    env.set_box((3.75, 0))
    with pytest.raises(ValueError):
        env.set_actor(True)
    assert env.reference().actor is None
