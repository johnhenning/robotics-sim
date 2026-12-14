# robotics-sim

Headless simulation, synthetic sensors and robot environments.

## Initial scope

Run deterministic MuJoCo ray scans with corridor(changed=True) or call humanoid(policy) with a Gymnasium Humanoid-v5 policy. Positions use metres in a Z-up world. Close the generator if stopping early. Zero actions exercise physics and do not maintain balance.

Extracted from johnhenning/slam-lab at 4ffd9d6 under its MIT license.

## Development

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -q
uv build --wheel
```

Import `robotics_sim` from Python 3.12. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.

## Closed-loop navigation

`robotics_sim.crossing.Crossing` simulates a fixed-heading planar cart. Construct
with `changed`, `crossing` and `seed`. Call `sense()` once per tick for noisy local
rays and incremental odometry, then `advance(vx, vy)` for ten physics substeps.
Only the evaluator and viewer should use `reference()`. Contact is latched.
The original scripted generator and Gymnasium Humanoid-v5 adapter are unchanged.

For sensor experiments, pass `range_noise` and `odom_noise` (independent Gaussian
standard deviations in metres, defaults 0.006 and 0.0015) and `dropout`
(independent probability per beam, default 0) to `Crossing`. All three accept
[0, 1]. Missing returns are omitted, so a failed scanner returns shape (0, 2).
An independent seeded mask keeps surviving rays and odometry comparable between
dropout settings. Call `sense()` exactly once at each tick for repeatability.

Between ticks call `set_box((x, y))` to place the one-metre square crate,
`set_box(None)` to remove it, or `set_actor(True/False)` to toggle cross traffic.
A removed crate sets `reference().box` to `None`. The actor resumes at the
current simulation time. Edits reject wall violations, overlaps with the cart
and obstructions of an enabled actor's lane. Contact stays latched. Record
edits with their ticks alongside the seed and constructor settings for replay.
