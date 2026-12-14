"""Paired native Fetch trials with a wrong delay estimate or per-command jitter."""

import argparse
import json
from contextlib import closing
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
) -> None:
    method = "scripted" if assumed is None else "predictive"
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
        obs = env.reset(seed)
        commands = []
        for index in indices:
            commands.append(actor(obs))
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
    parser.add_argument("experiment", choices=("mismatch", "jitter"))
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--start", type=int)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    jitter = args.experiment == "jitter"
    start = args.start if args.start is not None else (2600 if jitter else 2500)
    if start < 0 or args.count < 1:
        parser.error("Need a nonnegative starting seed and a positive count")
    seeds = range(start, start + args.count)
    with closing(FetchPickAndPlace()) as env:
        for actual in (None,) if jitter else (2, 3, 4):
            for assumed in (None, 3) if jitter else (None, 3, 2, 4):
                compare(env, seeds, actual, assumed, args.backend)


if __name__ == "__main__":
    main()
