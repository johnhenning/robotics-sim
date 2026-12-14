"""Optional, headless Gymnasium-Robotics Fetch manipulation environment."""

from dataclasses import dataclass
from importlib import import_module
from math import dist

import numpy as np
from numpy.typing import ArrayLike

Point = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Observation:
    """Idealized Gym kinematics in metres. No reward, success or achieved goal."""

    tick: int
    seconds: float
    gripper: Point
    relative_block: Point
    fingers: tuple[float, float]
    goal: Point


@dataclass(frozen=True, slots=True)
class Reference:
    """Post-action evaluation. Reset has no associated reward or success flag."""

    tick: int
    block: Point
    distance_m: float
    reward: float | None
    success: bool | None
    terminated: bool
    truncated: bool


def _point(values: np.ndarray) -> Point:
    x, y, z = values
    return float(x), float(y), float(z)


class FetchPickAndPlace:
    """Run the stock sparse-reward task. Reset before stepping and close after use."""

    def __init__(self) -> None:
        gym = import_module("gymnasium")
        try:
            robotics = import_module("gymnasium_robotics")
        except ModuleNotFoundError as exc:
            if exc.name != "gymnasium_robotics":
                raise
            raise RuntimeError("Install robotics-sim[manipulation] in an isolated env") from exc
        gym.register_envs(robotics)
        self._env = gym.make("FetchPickAndPlace-v4")
        self._reference: Reference | None = None
        self._closed = False

    def reset(self, seed: int) -> Observation:
        if self._closed:
            raise RuntimeError("Environment closed")
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self._reference = None
        state, _ = self._env.reset(seed=seed)
        return self._capture(state, 0, None, None, False, False)

    def step(self, action: ArrayLike) -> Observation:
        previous = self.reference()
        if previous.terminated or previous.truncated:
            raise RuntimeError("Episode complete, reset before stepping")
        command = np.asarray(action, dtype=float)
        if command.shape != (4,) or not np.all(np.abs(command) <= 1):
            raise ValueError("Expected four finite controls in [-1, 1]")
        state, reward, terminated, truncated, info = self._env.step(command.astype(np.float32))
        return self._capture(
            state, previous.tick + 1, float(reward), bool(info["is_success"]), terminated, truncated
        )

    def _capture(
        self,
        state: dict[str, np.ndarray],
        tick: int,
        reward: float | None,
        success: bool | None,
        terminated: bool,
        truncated: bool,
    ) -> Observation:
        obs = state["observation"]
        block = _point(state["achieved_goal"])
        goal = _point(state["desired_goal"])
        self._reference = Reference(
            tick, block, dist(block, goal), reward, success, terminated, truncated
        )
        return Observation(
            tick,
            tick * self._env.unwrapped.dt,
            _point(obs[:3]),
            _point(obs[6:9]),
            (float(obs[9]), float(obs[10])),
            goal,
        )

    def reference(self) -> Reference:
        if self._closed or self._reference is None:
            raise RuntimeError("Reset an open environment first")
        return self._reference

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._env.close()


def scripted_action(obs: Observation) -> np.ndarray:
    """Experimental 25 Hz feedback baseline. Approach, grasp, lift, then carry and hold."""
    relative = np.asarray(obs.relative_block)
    if obs.tick < 8:
        error = relative + [0, 0, 0.08]
    elif obs.tick < 19:
        error = relative + [0, 0, -0.005]
    elif obs.tick < 23:
        error = np.zeros(3)
    elif obs.tick < 29:
        error = np.array([0, 0, 0.025])
    else:
        error = np.asarray(obs.goal) - (np.asarray(obs.gripper) + relative)
    return np.append(np.clip(16 * error, -1, 1), 1 if obs.tick < 19 else -1)
