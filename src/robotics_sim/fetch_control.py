"""Controller selection for the isolated, simulated 25 Hz Fetch task."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import replace
from importlib import import_module
from math import isfinite

import numpy as np

from .fetch import Observation, scripted_action


def make_controller(
    method: str, delay_steps: int, *, backend: str = "cpp"
) -> Callable[[Observation], np.ndarray]:
    """Create a controller for one episode. The caller applies the actual FIFO delay."""
    if method not in ("scripted", "predictive", "filtered") or backend not in ("python", "cpp"):
        raise ValueError("Expected scripted, predictive or filtered and python or cpp")
    if type(delay_steps) is not int or not 0 <= delay_steps <= 4:
        raise ValueError("Expected delay between 0 and 4 ticks")
    horizon = 0 if method == "scripted" else delay_steps
    native = None
    if backend == "cpp":
        try:
            controller = import_module("robolab_fetch").FetchController
            native = (
                controller(horizon, filtered=True) if method == "filtered" else controller(horizon)
            )
        except ModuleNotFoundError as exc:
            if exc.name != "robolab_fetch":
                raise
            raise RuntimeError("Install the optional binding with --with ./fetch-native") from exc
    pending = deque([np.zeros(3)] * horizon, maxlen=horizon)
    estimate: np.ndarray | None = None
    assumed_applied = np.zeros(3)
    expected = 0

    def control(obs: Observation) -> np.ndarray:
        nonlocal expected, estimate, assumed_applied
        if type(obs.tick) is not int or obs.tick != expected or obs.tick >= 50:
            raise ValueError("Expected consecutive Fetch ticks 0 through 49")
        for point in (obs.gripper, obs.relative_block, obs.goal):
            if len(point) != 3 or not all(map(isfinite, point)):
                raise ValueError("Expected finite Fetch coordinates")
        if native is not None:
            action = np.asarray(native.step(obs.tick, obs.gripper, obs.relative_block, obs.goal))
        elif horizon or method == "filtered":
            if method == "filtered":
                measured = np.asarray([obs.gripper, obs.relative_block], dtype=float)
                if estimate is None:
                    estimate = measured
                else:
                    # Use the last predicted delivery, without any transport feedback.
                    move = 0.032 * assumed_applied
                    estimate[0] += move
                    if obs.tick < 23:
                        estimate[1] -= move
                    estimate = 0.35 * measured + 0.65 * estimate
                obs = replace(obs, gripper=tuple(estimate[0]), relative_block=tuple(estimate[1]))
            # Project queued motion at 32 mm per full-scale command. The block
            # stays on the table during approach and follows the grasp on carry.
            shift = 0.032 * sum(pending, start=np.zeros(3))
            relative = np.asarray(obs.relative_block) + (-shift if obs.tick < 19 else shift)
            action = scripted_action(replace(obs, relative_block=tuple(relative)))
            issued = action[:3].copy()
            assumed_applied = pending[0] if horizon else issued
            pending.append(issued)
        else:
            action = scripted_action(obs)
        expected += 1
        return action

    return control


def command_indices(delays: Iterable[int]) -> list[int | None]:
    """Map each tick to its applied command index, or None for startup zeros.

    Commands enter a FIFO every tick. Hold the last output until a new command
    arrives. When multiple commands arrive together, apply only the newest.
    """
    pending: deque[tuple[int, int]] = deque()
    applied = []
    selected = None
    release = 0
    for tick, delay in enumerate(delays):
        if type(delay) is not int or delay < 0:
            raise ValueError("Expected nonnegative integer delays")
        release = max(release, tick + delay)
        pending.append((release, tick))
        while pending and pending[0][0] <= tick:
            _, selected = pending.popleft()
        applied.append(selected)
    return applied
