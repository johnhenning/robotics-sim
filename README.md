# robotics-sim

Headless simulation, synthetic sensors and robot environments.

## Baseline scenes

`robotics_sim.scenes` owns the two generators and the `Frame` snapshot. Import
them directly from `robotics_sim`. Gymnasium and MuJoCo load when a generator
starts. The interactive cart and optional Fetch adapter have separate modules.

Run deterministic MuJoCo ray scans with corridor(changed=True) or call humanoid(policy) with a Gymnasium Humanoid-v5 policy. Positions use metres in a Z-up world. Close the generator if stopping early. Zero actions exercise physics and do not maintain balance.

`robotics_sim.geometry.capsule_geometry` refreshes MuJoCo state and returns world-space
endpoints and radii for capsules and spheres. Use it for body recordings after a step.
Keep policy inputs separate from this evaluator geometry.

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

Import `robotics_sim` from Python 3.14. See [the executable examples](tests/test_baseline.py).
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

## Optional Fetch manipulation

The [Gymnasium-Robotics task](https://robotics.farama.org/envs/fetch/pick_and_place/)
uses assets installed with its Python wheel. No dataset or trained weights are needed.
[Gymnasium-Robotics](https://pypi.org/project/gymnasium-robotics/1.4.2/) declares MIT
for its code. See its [asset attribution](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/assets/LICENSE.md)
and the [original Fetch package](https://github.com/fetchrobotics/fetch_ros/blob/indigo-devel/fetch_description/package.xml),
which lists CC BY-NC-ND 4.0. Review these terms before use. No meshes are redistributed here.

Run in an isolated process with `uv run --locked --isolated --extra manipulation python`.
The default lock uses MuJoCo 3.17.0. Fetch construction fails a joint type check
with that version and Gymnasium-Robotics 1.4.2. The manipulation extra selects
MuJoCo 3.8.0 with Python 3.14 wheels. Both configurations use NumPy 2.
The explicit `baseline` and `manipulation` extras are mutually
exclusive. The default environment does not need either extra.

[View the example](examples/guide/fetch_pick.py)

```sh
uv run --locked --isolated --extra manipulation examples/guide/fetch_pick.py
```

The controller receives idealized gripper XYZ, relative block XYZ, finger
displacements and the desired block position in metres, plus tick and simulated
seconds. Actions are four normalized values in [−1, 1] for XYZ increments and
gripper opening. The native step is 40 ms (25 Hz), with a 50-step time limit.
A successful step does not end the episode. The evaluator separately reads
absolute block position, distance, reward, success and termination flags.
The example controller grasps and holds the block near the goal. It assumes
perfect task observations and a fixed timing schedule. It does not model
perception errors or test release. This experiment is simulation only.

### Compare delayed Fetch commands

The [paired experiment](examples/guide/fetch_delay.py) runs the same resets with
each policy. It delays all four simulated controls by a fixed number of 40 ms
ticks, filling the initial queue with zeros. A fresh
`robotics_sim.fetch_control.make_controller(method, delay_steps)` expects one
observation per tick, starting at zero. The caller applies the delay.
The existing `scripted_action` remains available.

```sh
uv run --locked --isolated --extra manipulation --with ./fetch-native examples/guide/fetch_delay.py --delay 3 --start 2400 --count 32 --verify
uv run --locked --isolated --extra manipulation examples/guide/fetch_delay.py --backend python --delay 3
```

The default [C++20 policy](fetch-native/include/fetch_control.hpp) uses an
isolated pybind11 build. The [Python reference](src/robotics_sim/fetch_control.py)
also runs without that build. The `--verify` option compares every command
with the Python result. Use `--delay` from 0 to 4. The scripted policy acts on
the current error, which can overshoot while earlier commands are still in
flight. The predictive policy estimates a 32 mm displacement per full-scale
queued command on each axis. Before grasp it predicts the gripper's approach
to a stationary block. During carry it assumes the block moves with the gripper.

Seeds 0–15 informed the design. On held-out seeds 2400–2431, the following
counts use the stock task's success flag after 50 steps. All 16,000 C++
commands across these runs matched Python exactly on the same observations.

| Delay | Scripted successes | Predictive successes |
| --- | ---: | ---: |
| 0 ms | 32/32 | 32/32 |
| 40 ms | 32/32 | 32/32 |
| 80 ms | 27/32 | 32/32 |
| 120 ms | 4/32 | 32/32 |
| 160 ms | 1/32 | 32/32 |

At 120 ms, mean final block-to-goal distance fell from 134.18 mm to 1.36 mm.
This tests carry and hold with idealized sensing and known constant latency.

### Delay mismatch and jitter

[Run the robustness experiment](examples/guide/fetch_robustness.py) to vary
the actual delay independently of the predictor. The commands emit one JSON
line per configuration with success counts, per-seed final errors in mm and
command delivery statistics. Append `--backend python` to use the reference.

```sh
uv run --locked --isolated --extra manipulation --with ./fetch-native examples/guide/fetch_robustness.py mismatch
uv run --locked --isolated --extra manipulation --with ./fetch-native examples/guide/fetch_robustness.py jitter
```

- **Mismatch** uses seeds 2500–2531. Each episode has a constant delay of
  2, 3 or 4 ticks. Across those 96 trials per policy, scripted succeeded
  37 times. Predictors assuming 2, 3 or 4 ticks succeeded 94, 96 and 93
  times respectively. The three-tick predictor averaged 2.98 mm final error.
- **Jitter** uses seeds 2600–2631. Each command draws a delay of 2, 3 or 4
  ticks with equal probability. Commands cannot overtake earlier ones.
  The newest command due on a tick wins. Otherwise the actuator holds
  its previous command, starting at zero. The two policies shared schedules
  with 542 holds after startup and 540 superseded commands. The three-tick
  predictor succeeded on 32/32 trials with 5.90 mm mean final error.
  Scripted succeeded on 8/32 with 247.95 mm mean final error.

The predictor assumes each issued command executes once. It receives no
delivery feedback. These results cover bounded simulated latency and
idealized sensing. Release and physical manipulation remain untested.

### Filter noisy Fetch observations

Use `make_controller("filtered", 3)` to combine delay prediction with
motion filtering. Add `backend="python"` to use the reference. Both
implementations initialize the estimate from the first observation.
At each later tick, they propagate it using the last command assumed
to have arrived. The filter assumes the block stays still until lift
at tick 23, then moves with the gripper. Each update gives 35% weight
to the new measurement and 65% to the propagated estimate.

```sh
uv run --locked --isolated --extra manipulation --with ./fetch-native examples/guide/fetch_robustness.py noise --verify
```

This experiment combines the jitter schedule with independent Gaussian
noise on each gripper and relative block coordinate. The desired goal
stays exact. Each policy sees the same resets, command delays and noise
draws. The evaluator checks final distance after 50 steps. Seeds in
2700–2963 informed filter selection. These comparisons used seeds
3000–3063 at each noise level, with a three-tick delay estimate.

| Noise SD | Predictive successes | Filtered successes | Predictive mean error | Filtered mean error |
| --- | ---: | ---: | ---: | ---: |
| 0 mm | 64/64 | 64/64 | 3.45 mm | 2.46 mm |
| 2 mm | 64/64 | 64/64 | 8.37 mm | 3.93 mm |
| 5 mm | 62/64 | 64/64 | 20.02 mm | 6.93 mm |
| 10 mm | 48/64 | 64/64 | 52.66 mm | 13.16 mm |

At 10 mm, the 95th percentile of final error fell from 205.55 to
22.90 mm. All 25,600 native commands across the 512 simulated episodes
matched the Python reference exactly on the Mac mini. This test covers
white noise and bounded jitter. It leaves sensor bias and dropouts untested.

## Compare corridor policies

Run locally in headless MuJoCo. These policies issue simulation actions only.

```bash
uv run --locked robotics-sim methods
uv run --locked robotics-sim run --method brake --seed 41
uv run --locked robotics-sim compare --methods direct brake detour --seed 41
uv run --locked robotics-sim benchmark --seed 41
```

Each cart starts at the known launch pose and integrates noisy odometry
at 30 Hz. Direct tracks the goal at up to 1.05 m/s. Brake vetoes motion
on an empty scan or a return within 55 cm ahead and 32 cm laterally.
Detour follows a hand-authored route via (4.7, 1.25) and (7.9, 1.25) m.
It has no reactive avoidance. No policy reads simulator truth.

Pass a JSON object with `--config FILE`. The default `changed` is true
(crate in the centre), `crossing` is false (no actor), ray `dropout` is
zero (0–1), and `ticks` is 420 (1–900). Each trial stops at the first
contact, estimated arrival within 7 cm or budget exhaustion.
The evaluator scores success within 15 cm of the actual goal without
contact. Minimum clearance samples the tick boundaries. Elapsed seconds
measure simulated time, so early collisions can yield short runs.

## Native Gymnasium body metrics

The C++20 header `include/robotics_sim/body_metrics.hpp` implements the
standard Ant-v5, Swimmer-v5 and Humanoid-v5 observations, termination
checks and rewards used by Studio. Construct a fresh `BodyMetrics` from
the MuJoCo model for each run. Take the progress sample before advancing,
then call `evaluate` after the physics steps and force update, before any
viewer refreshes geometry. The caller handles time limits. Exercise
the layouts with `sh tests/cpp/check_bodies.sh` after the default sync.

The wheel installs `include/robotics_sim/body_metrics.hpp` under the Python
environment prefix. [The wheel check](tests/check_wheel.py) locates it through
distribution metadata. For editable installs, use the checkout's `include`
directory. Consumers also need the matching MuJoCo headers and library.

### Test sliding friction and torso ballast

Use `robotics_sim.conditions.set_conditions(model, data, friction=0.4, payload=0.1)`
once on a **fresh** Ant-v5 or Humanoid-v5 model and its matching data before
the first seeded Gymnasium reset. Construct a new model for each condition.
The defaults of 1.0 and 0.0 leave the simulation untouched.

- `friction` sets the sliding coefficient on all colliding geoms, from 0.2 to
  1.5. Both surfaces must change because these tasks combine sliding friction
  using the larger coefficient. Spin and rolling friction are unchanged.
- `payload` ranges from 0 to 0.25 as a fraction of original total mass.
  The function returns the added kilograms. The ballast has the same
  distributed inertia per kilogram as the original torso.
- On Humanoid-v5, `payload_offset_m` shifts the added mass by up to 0.05 m
  along torso-local X, positive forward. Its default is zero. The simulator
  recomputes the combined center of mass and principal inertia using the
  parallel-axis theorem before reset. The load is rigid. Collision geometry
  and actuator strength stay unchanged. A nonzero offset requires a payload.

[The executable tests](tests/test_conditions.py) compare initial poses and
velocities with identical seeds, check total mass and inertia and inspect
actual floor contacts. Run them with `uv run pytest -q tests/test_conditions.py`.

## Native road experiments

The header [driving.hpp](include/robotics_sim/driving.hpp) provides a
standalone C++20 simulator for the `city`, `crosswalk`, `highway`, `merge`
and `braking` scenarios. Run `sh tests/cpp/check_driving.sh` for the
[executable checks](tests/cpp/driving.cpp). Only a C++20 compiler is needed.

```cpp
#include <robotics_sim/driving.hpp>

int main() {
    robotics_sim::driving::Episode scene("merge", 41, "normal", "busy");
    for (;;) {
        const auto frame = scene.step();
        if (!frame.done.empty()) return frame.done == "goal" ? 0 : 1;
    }
}
```

Use seeds 0–999999, the `normal` or `cautious` profile, and `standard` or
`busy` traffic. Frame zero shows the initial state. Subsequent frames arrive
at 30 Hz of simulated time and include the next steering and acceleration
commands, a sampled route, signal, decision, and signed footprint clearance
in metres. Positive X points east, positive Y north and yaw is in radians.
Stop calling `step()` after `goal`, `collision` or `timeout` (tick 590).

A kinematic bicycle follows the route using pure pursuit. The driver uses
idealized current traffic poses and speeds. The evaluator checks oriented
rectangles at 120 Hz. Background traffic follows scripted paths. These
simulation fixtures do not establish real-world driving safety.

### Sensor-driven and procedural episodes

Use mode `random` to sample a street, T-junction, four-way junction,
on-ramp or motorway. `episode.layout()` returns the static map, launch
prior, realized scenario, lane width, lane count and ramp geometry in
metres. A fixed seed keeps the road geometry when comparing traffic
densities or driving profiles.

For sensor-driven control, call `episode.step_with(adapter)`. The
adapter is part of the simulator. It receives a tick, ego vehicle,
surrounding actors and light, calls [SensorRig::capture](include/robotics_sim/road_sensors.hpp)
and passes only the returned measurements to the controller. Its
`detail::Plan` applies to the next interval. The no-argument `step()`
retains the earlier perfect-state baseline for explicit comparisons.

The camera produces a 512 × 48 cylindrical RGB panorama with a depth
buffer, a 1.35 m optical centre and a 512/(2π) vertical focal length.
The 720-beam scanner returns first hits with 2% dropout and range noise
up to 3 cm. Both face east at zero yaw and sweep clockwise, with forward
at the centre. Detections of reflective poles have local XY coordinates
and no landmark identity. The sensor packet also includes noisy wheel
speed and heading. It has no object IDs or world poses. Synthetic scene
colours and the regular pole map simplify recognition and localization.
Run `sh tests/cpp/check_driving.sh` for sensor, map and policy checks.
