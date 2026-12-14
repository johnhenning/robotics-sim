from contextlib import closing
from importlib.util import find_spec

import numpy as np
import pytest

from robotics_sim.fetch import FetchPickAndPlace, scripted_action

available = find_spec("gymnasium_robotics") is not None
requires_fetch = pytest.mark.skipif(not available, reason="Optional manipulation extra")


@pytest.mark.skipif(available, reason="Runs in the default environment")
def test_actionable_install_hint() -> None:
    with pytest.raises(RuntimeError, match="manipulation"):
        FetchPickAndPlace()


@requires_fetch
def test_seeded_episode_and_observation_boundary() -> None:
    with closing(FetchPickAndPlace()) as env:
        first = env.reset(41)
        assert first.tick == 0 and first.seconds == 0
        assert env.reference().reward is None and env.reference().success is None
        assert not any(
            hasattr(first, key) for key in ("block", "reward", "success", "achieved_goal")
        )
        initial = env.reference()
        next_obs = env.step([0.3, 0, 0, -1])
        assert next_obs.tick == 1 and next_obs.seconds == pytest.approx(0.04)
        assert next_obs.gripper != first.gripper
        assert env.reset(7) != first
        assert env.reset(41) == first
        assert env.reference() == initial
        assert env.step([0.3, 0, 0, -1]) == next_obs


@requires_fetch
def test_bad_inputs_and_cleanup() -> None:
    with closing(FetchPickAndPlace()) as env:
        with pytest.raises(RuntimeError):
            env.step(np.zeros(4))
        with pytest.raises(ValueError):
            env.reset(-1)
        env.reset(42)
        for value in (np.zeros(3), np.zeros((1, 4)), np.full(4, 1.000000001), np.full(4, np.nan)):
            with pytest.raises(ValueError):
                env.step(value)
        assert env.reference().tick == 0
    env.close()
    with pytest.raises(RuntimeError):
        env.reset(1)


@requires_fetch
def test_scripted_feedback_and_time_limit() -> None:
    with closing(FetchPickAndPlace()) as env:
        obs = env.reset(1)
        for _ in range(50):
            obs = env.step(scripted_action(obs))
        result = env.reference()
        assert result.tick == 50 and result.truncated and not result.terminated
        assert result.success and result.reward == 0 and result.distance_m < 0.05
        assert result.block[2] > 0.7
        with pytest.raises(RuntimeError):
            env.step(np.zeros(4))
        assert env.reset(1).tick == 0
