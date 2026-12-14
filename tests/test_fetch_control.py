"""Policy-level tests work without Gymnasium-Robotics or a native build."""

from collections import deque
from contextlib import closing
from dataclasses import replace
from importlib.util import find_spec

import numpy as np
import pytest

from robotics_sim.fetch import FetchPickAndPlace, Observation, scripted_action
from robotics_sim.fetch_control import command_indices, make_controller

native = find_spec("robolab_fetch") is not None
backends = [
    "python",
    pytest.param("cpp", marks=pytest.mark.skipif(not native, reason="Optional C++ binding")),
]
first = Observation(0, 0.0, (1.0, 1.0, 0.5), (0.05, 0.0, -0.08), (0.0, 0.0), (1.2, 1.0, 0.7))


@pytest.mark.parametrize("backend", backends)
def test_compensation(backend: str) -> None:
    scripted = make_controller("scripted", 3, backend=backend)
    predicted = make_controller("predictive", 3, backend=backend)
    zero = make_controller("predictive", 0, backend=backend)
    for i in range(50):
        obs = replace(first, tick=i, seconds=i / 25)
        raw = scripted_action(obs)
        np.testing.assert_array_equal(scripted(obs), raw)
        np.testing.assert_array_equal(zero(obs), raw)
        action = predicted(obs)
        assert np.all(np.abs(action) <= 1) and action[3] == raw[3]
        if i == 1:
            assert action[0] == pytest.approx(16 * (0.05 - 0.032 * 0.8))
        if i == 0 or 19 <= i < 29:
            np.testing.assert_array_equal(action, raw)
    with pytest.raises(ValueError):
        predicted(replace(first, tick=50))


@pytest.mark.parametrize("backend", backends)
def test_sequence_and_inputs(backend: str) -> None:
    for method, delay in [
        ("missing", 1),
        ("predictive", -1),
        ("scripted", True),
        ("predictive", 5),
    ]:
        with pytest.raises(ValueError):
            make_controller(method, delay, backend=backend)
    control = make_controller("predictive", 2, backend=backend)
    for bad in [replace(first, tick=1), replace(first, goal=(0.0, np.nan, 1.0))]:
        with pytest.raises(ValueError):
            control(bad)
    control(first)
    with pytest.raises(ValueError):
        control(first)


def test_default_backend() -> None:
    if native:
        np.testing.assert_array_equal(
            make_controller("predictive", 2)(first), scripted_action(first)
        )
    else:
        with pytest.raises(RuntimeError, match="fetch-native"):
            make_controller("predictive", 2)
    with pytest.raises(ValueError):
        make_controller("predictive", 2, backend="other")


@pytest.mark.skipif(find_spec("gymnasium_robotics") is None, reason="Optional manipulation extra")
@pytest.mark.parametrize("backend", backends)
def test_delayed_hold(backend: str) -> None:
    with closing(FetchPickAndPlace()) as env:
        obs = env.reset(1)
        queue = deque([np.zeros(4)] * 3)
        control = make_controller("predictive", 3, backend=backend)
        reference = make_controller("predictive", 3, backend="python")
        for _ in range(50):
            action = control(obs)
            np.testing.assert_array_equal(action, reference(obs))
            queue.append(action)
            obs = env.step(queue.popleft())
        result = env.reference()
        assert result.success and result.truncated and result.distance_m < 0.05


def test_fifo_schedule() -> None:
    assert command_indices([0] * 4) == [0, 1, 2, 3]
    assert command_indices([2] * 4) == [None, None, 0, 1]
    # Releases 2, 5, 5, 5, 8, 9, 10. Tick 4 holds the first command even
    # though command 2 would already be due without FIFO ordering.
    assert command_indices([2, 4, 2, 2, 4, 4, 4]) == [None, None, 0, 0, 0, 3, 3]
    for bad in (-1, True):
        with pytest.raises(ValueError):
            command_indices([bad])
