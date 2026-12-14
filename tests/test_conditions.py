"""Exercise contact and payload changes on stock simulation assets."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from robotics_sim.conditions import set_conditions

gym = import_module("gymnasium")
mj = import_module("mujoco")


@pytest.mark.parametrize("task", ["Ant-v5", "Humanoid-v5"])
@pytest.mark.parametrize(("mu", "load"), [(0.2, 0.25), (0.4, 0.1), (1.5, 0.0)])
def test_ballast_and_contact(task: str, mu: float, load: float) -> None:
    with gym.make(task) as env, gym.make(task) as reference:
        m, d = env.unwrapped.model, env.unwrapped.data
        old = reference.unwrapped.model
        total = mj.mj_getTotalmass(old)
        torso = m.body("torso").id
        assert set_conditions(m, d, friction=mu, payload=load) == pytest.approx(total * load)
        assert mj.mj_getTotalmass(m) == pytest.approx(total * (1 + load))
        assert m.body_subtreemass[torso] == pytest.approx(total * (1 + load))
        expected = old.body_mass.copy()
        expected[torso] += total * load
        np.testing.assert_allclose(m.body_mass, expected)
        np.testing.assert_array_equal(m.body_ipos, old.body_ipos)
        np.testing.assert_array_equal(m.body_iquat, old.body_iquat)
        np.testing.assert_allclose(
            m.body_inertia[1:] / m.body_mass[1:, None],
            old.body_inertia[1:] / old.body_mass[1:, None],
        )
        np.testing.assert_array_equal(m.geom_friction[:, 1:], old.geom_friction[:, 1:])
        env.reset(seed=7101)
        reference.reset(seed=7101)
        np.testing.assert_array_equal(d.qpos, reference.unwrapped.data.qpos)
        np.testing.assert_array_equal(d.qvel, reference.unwrapped.data.qvel)
        contacts = 0
        for _ in range(175):
            mj.mj_step(m, d)
            for contact in d.contact:
                if m.geom("floor").id in contact.geom:
                    assert contact.dim == 3
                    np.testing.assert_array_equal(contact.friction[:2], [mu, mu])
                    contacts += 1
        assert contacts > 0


def test_defaults_and_invalid_conditions() -> None:
    with gym.make("Ant-v5") as env, gym.make("Swimmer-v5") as other:
        m, d = env.unwrapped.model, env.unwrapped.data
        snapshot = m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy()
        assert set_conditions(m, d) == 0.0
        bad: list[Any] = [False, True, None, "0.25", np.nan, np.inf, -np.inf]
        for value in [*bad, -0.01, 0.251]:
            with pytest.raises(ValueError, match="payload"):
                set_conditions(m, d, friction=0.4, payload=value)
        for value in [*bad, 0.19, 1.51]:
            with pytest.raises(ValueError, match="friction"):
                set_conditions(m, d, friction=value, payload=0.1)
        with pytest.raises(ValueError, match="matching"):
            set_conditions(m, other.unwrapped.data, payload=0.1)
        with pytest.raises(ValueError, match="stock"):
            set_conditions(other.unwrapped.model, other.unwrapped.data, payload=0.1)
        env.reset(seed=7)
        mj.mj_step(m, d)
        with pytest.raises(ValueError, match="fresh"):
            set_conditions(m, d, payload=0.1)
        for array, prior in zip(
            (m.body_mass, m.body_inertia, m.geom_friction), snapshot, strict=True
        ):
            np.testing.assert_array_equal(array, prior)


def _inertia(orientation: np.ndarray, moments: np.ndarray) -> np.ndarray:
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, orientation)
    axes = matrix.reshape(3, 3)
    return axes @ np.diag(moments) @ axes.T


@pytest.mark.parametrize("offset", [-0.05, -0.02, 0.02, 0.05])
@pytest.mark.parametrize("load", [0.10, 0.15, 0.25])
def test_offset_parallel_axis(offset: float, load: float) -> None:
    with gym.make("Humanoid-v5") as env, gym.make("Humanoid-v5") as stock:
        m, d = env.unwrapped.model, env.unwrapped.data
        old = stock.unwrapped.model
        i = m.body("torso").id
        mass = old.body_mass[i]
        pos = old.body_ipos[i]
        inertia = _inertia(old.body_iquat[i], old.body_inertia[i])
        p = pos + [offset, 0.0, 0.0]
        added = set_conditions(m, d, payload=load, payload_offset_m=offset)
        assert added == pytest.approx(load * mj.mj_getTotalmass(old))
        assert m.body_subtreemass[i] == pytest.approx(mj.mj_getTotalmass(old) + added)
        center = m.body_ipos[i]
        np.testing.assert_allclose(center * m.body_mass[i], mass * pos + added * p, atol=1e-14)
        expected = inertia.copy() + inertia * added / mass
        for weight, r in ((mass, pos - center), (added, p - center)):
            expected += weight * ((r @ r) * np.eye(3) - np.outer(r, r))
        np.testing.assert_allclose(
            _inertia(m.body_iquat[i], m.body_inertia[i]), expected, atol=1e-13
        )
        np.testing.assert_array_equal(m.geom_pos, old.geom_pos)
        np.testing.assert_array_equal(m.geom_size, old.geom_size)
        env.reset(seed=42)
        stock.reset(seed=42)
        np.testing.assert_array_equal(d.qpos, stock.unwrapped.data.qpos)
        np.testing.assert_array_equal(d.qvel, stock.unwrapped.data.qvel)
        mj.mj_step(m, d, nstep=5)
        assert np.isfinite(d.qvel).all()


def test_invalid_offset_is_atomic() -> None:
    with gym.make("Humanoid-v5") as env, gym.make("Ant-v5") as ant:
        m, d = env.unwrapped.model, env.unwrapped.data
        snapshot = [
            a.copy()
            for a in (m.body_mass, m.body_inertia, m.body_ipos, m.body_iquat, m.geom_friction)
        ]
        bad: list[Any] = [True, None, "0", np.nan, np.inf, -0.051, 0.051]
        for value in bad:
            with pytest.raises(ValueError, match="offset"):
                set_conditions(m, d, friction=0.4, payload=0.1, payload_offset_m=value)
        with pytest.raises(ValueError, match="payload"):
            set_conditions(m, d, payload_offset_m=0.05)
        with pytest.raises(ValueError, match="Humanoid"):
            set_conditions(
                ant.unwrapped.model, ant.unwrapped.data, payload=0.1, payload_offset_m=0.05
            )
        for arr, prior in zip(
            (m.body_mass, m.body_inertia, m.body_ipos, m.body_iquat, m.geom_friction),
            snapshot,
            strict=True,
        ):
            np.testing.assert_array_equal(arr, prior)
