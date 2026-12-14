"""Deterministic policy comparisons in the headless MuJoCo corridor."""

from functools import partial
from math import dist
from typing import Any

import numpy as np
from robolab_methods import Method, serve

from .crossing import GOAL, HZ, START, Crossing


def _run(policy: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if unknown := config.keys() - {"ticks", "changed", "crossing", "dropout"}:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    ticks = config.get("ticks", 420)
    changed = config.get("changed", True)
    crossing = config.get("crossing", False)
    dropout = config.get("dropout", 0.0)
    if type(ticks) is not int or not 1 <= ticks <= 900:
        raise ValueError("Expected 1 to 900 ticks")
    if type(changed) is not bool or type(crossing) is not bool:
        raise ValueError("Expected boolean changed and crossing")
    env = Crossing(seed=seed, changed=changed, crossing=crossing, dropout=dropout)
    route = [(4.7, 1.25), (7.9, 1.25), GOAL] if policy == "detour" else [GOAL]
    estimate = np.array(START)
    truth = env.reference()
    clearance = truth.clearance
    path = 0.0
    steps = 0
    for _ in range(ticks):
        obs = env.sense()
        estimate += obs.delta
        if dist(estimate, route[0]) < 0.07:
            route.pop(0)
            if not route:
                break
        velocity = route[0] - estimate
        velocity *= min(3.0, 1.05 / np.linalg.norm(velocity))
        if policy == "brake":
            x, y = obs.local_xy.T
            if not len(x) or np.any((x > 0) & (x < 0.55) & (np.abs(y) < 0.32)):
                velocity[:] = 0
        env.advance(*velocity)
        steps += 1
        previous = truth.cart
        truth = env.reference()
        path += dist(previous, truth.cart)
        clearance = min(clearance, truth.clearance)
        if truth.contact:
            break

    error = dist(truth.cart, GOAL)
    return {
        "metrics": {
            "goal_error_m": error,
            "contact": int(truth.contact),
            "reached": int(not truth.contact and error <= 0.15),
            "min_clearance_m": clearance,
            "path_m": path,
            "elapsed_s": steps / HZ,
        },
        "steps": steps,
        "ticks": ticks,
        "changed": changed,
        "crossing": crossing,
        "dropout": dropout,
    }


def methods() -> list[Method]:
    return [
        Method("direct", "Odometry-only goal tracking", partial(_run, "direct")),
        Method("brake", "Goal tracking with a frontal range veto", partial(_run, "brake")),
        Method("detour", "Track two fixed side-lane waypoints", partial(_run, "detour")),
    ]


def main() -> None:
    serve("robotics-sim", methods())
