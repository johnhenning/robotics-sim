"""Paired simulated Fetch trials under delay mismatch, jitter and observation noise."""

import argparse
import json
from contextlib import closing
from dataclasses import replace
from statistics import fmean

import numpy as np

from robotics_sim.fetch import FetchPickAndPlace
from robotics_sim.fetch_control import command_indices, make_controller

STEPS = 50


def schedule(seed: int, delay: int | None) -> list[int | None]:
    if delay is not None:
        return command_indices([delay] * STEPS)
    # Separate the transport RNG from the environment reset.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 41]))
    return command_indices(rng.integers(2, 5, size=STEPS).tolist())


def compare(
    env: FetchPickAndPlace,
    seeds: range,
    actual: int | None,
    assumed: int | None,
    backend: str,
    *,
    noise_mm: int | None = None,
    filtered: bool = False,
    verify: bool = False,
) -> None:
    method = "scripted" if assumed is None else "predictive"
    if filtered:
        method = "filtered"
    errors = []
    failed = []
    held = superseded = 0
    for seed in seeds:
        indices = schedule(seed, actual)
        active = [i for i in indices if i is not None]
        used = len(set(active))
        held += len(active) - used
        superseded += active[-1] + 1 - used
        actor = make_controller(method, assumed or 0, backend=backend)
        reference = make_controller(method, assumed or 0, backend="python") if verify else None
        # Pair the same six standard-normal draws per tick across noise levels and methods.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 235]))
        obs = env.reset(seed)
        commands = []
        for index in indices:
            if noise_mm:
                gripper, relative = rng.normal(size=(2, 3)) * noise_mm / 1000
                obs = replace(
                    obs,
                    gripper=tuple(obs.gripper + gripper),
                    relative_block=tuple(obs.relative_block + relative),
                )
            action = actor(obs)
            if reference is not None:
                np.testing.assert_array_equal(action, reference(obs))
            commands.append(action)
            obs = env.step(np.zeros(4) if index is None else commands[index])
        result = env.reference()
        if not result.truncated or result.terminated:
            raise RuntimeError("Expected the standard 50-step time limit")
        if not result.success:
            failed.append(seed)
        errors.append(1000 * result.distance_m)
    print(
        json.dumps(
            {
                "method": method,
                "backend": backend,
                "seed_start": seeds.start,
                "count": len(seeds),
                "delay_ticks": actual if actual is not None else "jitter",
                "assumed_ticks": assumed,
                **({"noise_mm": noise_mm} if noise_mm is not None else {}),
                **({"verified_against_python": True} if verify else {}),
                "holds_after_start": held,
                "superseded": superseded,
                "successes": len(seeds) - len(failed),
                "failed_seeds": failed,
                "mean_mm": fmean(errors),
                "p95_mm": float(np.percentile(errors, 95)),
                "max_mm": max(errors),
                "final_errors_mm_by_seed": errors,
            },
            allow_nan=False,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("mismatch", "jitter", "noise"))
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--start", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--verify", action="store_true", help="Compare each command with Python")
    args = parser.parse_args()
    defaults = {"mismatch": (2500, 32), "jitter": (2600, 32), "noise": (3000, 64)}
    first, size = defaults[args.experiment]
    start = args.start if args.start is not None else first
    count = args.count if args.count is not None else size
    if start < 0 or count < 1:
        parser.error("Need a nonnegative starting seed and a positive count")
    seeds = range(start, start + count)
    with closing(FetchPickAndPlace()) as env:
        if args.experiment == "noise":
            for noise in (0, 2, 5, 10):
                for filtered in (False, True):
                    compare(
                        env,
                        seeds,
                        None,
                        3,
                        args.backend,
                        noise_mm=noise,
                        filtered=filtered,
                        verify=args.verify,
                    )
            return
        jitter = args.experiment == "jitter"
        for actual in (None,) if jitter else (2, 3, 4):
            for assumed in (None, 3) if jitter else (None, 3, 2, 4):
                compare(env, seeds, actual, assumed, args.backend, verify=args.verify)


if __name__ == "__main__":
    main()
