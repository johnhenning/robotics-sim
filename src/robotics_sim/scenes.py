"""Headless physics adapters. All positions are metres in Z-up world coordinates."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import import_module

import numpy as np

from .geometry import capsule_geometry


@dataclass(frozen=True)
class Frame:
    seconds: float
    segments: np.ndarray
    radii: np.ndarray
    contacts: int
    done: bool


def humanoid(
    policy: Callable[[np.ndarray], np.ndarray], *, seed: int = 0, steps: int = 250
) -> Iterator[Frame]:
    """Run Humanoid-v5. Close the generator on early exit."""
    if steps < 1:
        raise ValueError("steps must be positive")
    gym = import_module("gymnasium")
    env = gym.make("Humanoid-v5")
    try:
        obs, _ = env.reset(seed=seed)
        m, d = env.unwrapped.model, env.unwrapped.data
        done = False
        for step in range(steps + 1):
            segments, radii = capsule_geometry(m, d)
            yield Frame(float(d.time), segments, radii, int(d.ncon), done)
            if step == steps or done:
                break
            action = np.asarray(policy(obs.copy()), dtype=env.action_space.dtype)
            if not env.action_space.contains(action):
                raise ValueError("Invalid humanoid action")
            obs, _, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
    finally:
        env.close()


def corridor(
    *, changed: bool = False, count: int = 60
) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
    """Scripted range sensor. Return time, origin and world hits for two scene variants."""
    if count < 2:
        raise ValueError("Need at least two samples")
    mj = import_module("mujoco")
    y = 0 if changed else 1.5
    model = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <geom type="box" pos="4 2 1" size="5 .1 1"/>
        <geom type="box" pos="4 -2 1" size="5 .1 1"/>
        <geom type="box" pos="9 0 1" size=".1 2 1"/>
        <geom type="box" pos="6 {y} .5" size=".3 .3 .5"/>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    theta = np.linspace(-np.pi / 2, np.pi / 2, 181)
    directions = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    geom = np.zeros(1, np.int32)
    for i, x in enumerate(np.linspace(0, 4, count)):
        origin = np.array([x, 0.0, 0.6])
        ranges = np.array(
            [mj.mj_ray(model, data, origin, v, None, True, -1, geom) for v in directions]
        )
        valid = ranges >= 0
        yield i / 30, origin, origin + directions[valid] * ranges[valid, None]
