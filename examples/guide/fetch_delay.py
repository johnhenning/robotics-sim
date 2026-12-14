"""Paired local simulations with deterministic actuator delay on FetchPickAndPlace-v4."""

import argparse
import json
from collections import deque
from contextlib import closing
from statistics import fmean

import numpy as np

from robotics_sim.fetch import FetchPickAndPlace
from robotics_sim.fetch_control import make_controller


def run(
    env: FetchPickAndPlace, seed: int, delay: int, method: str, backend: str, verify: bool
) -> tuple[bool, float]:
    control = make_controller(method, delay, backend=backend)
    reference = make_controller(method, delay, backend="python") if verify else None
    queue = deque([np.zeros(4)] * delay)
    observation = env.reset(seed)
    for _ in range(50):
        action = control(observation)
        if reference is not None:
            np.testing.assert_array_equal(action, reference(observation))
        queue.append(action)
        observation = env.step(queue.popleft())
        result = env.reference()
        if result.terminated or result.truncated:
            return bool(result.success), result.distance_m
    raise RuntimeError("Expected the standard 50-step limit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=int, default=3, choices=range(5))
    parser.add_argument("--start", type=int, default=2400)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--verify", action="store_true", help="Compare each command with Python")
    args = parser.parse_args()
    if args.count < 1 or args.start < 0:
        parser.error("Need a nonnegative starting seed and a positive count")
    with closing(FetchPickAndPlace()) as env:
        for method in ("scripted", "predictive"):
            failures = []
            distances = []
            for seed in range(args.start, args.start + args.count):
                success, distance = run(env, seed, args.delay, method, args.backend, args.verify)
                distances.append(distance)
                if not success:
                    failures.append(seed)
            print(
                json.dumps(
                    {
                        "method": method,
                        "backend": args.backend,
                        "seed_start": args.start,
                        "delay_steps": args.delay,
                        "count": args.count,
                        "successes": args.count - len(failures),
                        "mean_final_distance_m": fmean(distances),
                        "failed_seeds": failures,
                        "verified_against_python": args.verify,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
