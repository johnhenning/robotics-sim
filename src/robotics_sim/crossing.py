"""Closed-loop MuJoCo fixture. The planar cart has fixed heading and two velocity servos."""

from dataclasses import dataclass
from importlib import import_module
from math import hypot, isfinite

import numpy as np

HZ = 30
WALL = 2.5
LENGTH = 10.0
RADIUS = 0.24
ACTOR_X = 3.75
ACTOR_RADIUS = 0.23
BOX_X = 6.35
BOX_HALF = 0.5
GOAL = (9.1, 0.0)
START = (0.9, 0.0)
PRIOR = (BOX_X, -1.67)


@dataclass(frozen=True)
class Observation:
    """No world poses, simulator geometry IDs or scenario flags."""

    tick: int
    delta: np.ndarray
    local_xy: np.ndarray


@dataclass(frozen=True)
class Reference:
    cart: tuple[float, float]
    box: tuple[float, float] | None
    actor: tuple[float, float] | None
    clearance: float
    contact: bool


def _box_distance(x: float, y: float, box: tuple[float, float]) -> float:
    return hypot(max(abs(x - box[0]) - BOX_HALF, 0), max(abs(y - box[1]) - BOX_HALF, 0))


def _actor_y(t: float) -> float:
    return 1.95 - abs((t * 0.68) % 7.8 - 3.9)


class Crossing:
    """Fixed 30 Hz sensor/control ticks over 300 Hz physics. Actions in m/s."""

    def __init__(
        self,
        *,
        changed: bool,
        crossing: bool,
        seed: int,
        range_noise: float = 0.006,
        odom_noise: float = 0.0015,
        dropout: float = 0.0,
    ) -> None:
        for value in (range_noise, odom_noise, dropout):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("Noise and dropout must be in [0, 1]")
        self._range_noise = range_noise
        self._odom_noise = odom_noise
        self._dropout = dropout
        # A second stream keeps surviving rays and odometry paired across dropout sweeps.
        self._mask_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self._mj = import_module("mujoco")
        self._rng = np.random.default_rng(seed)
        self._box: tuple[float, float] | None = (BOX_X, 0.0) if changed else PRIOR
        self._crossing = crossing
        self._tick = 0
        self._contact = False
        self._delta = np.zeros(2)
        self._model = self._mj.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep="{1 / (10 * HZ)}" gravity="0 0 0" integrator="implicitfast"/>
          <worldbody>
            <geom type="box" pos="5 -2.6 0" size="5.2 .1 .6"/>
            <geom type="box" pos="5 2.6 0" size="5.2 .1 .6"/>
            <geom type="box" pos="-.1 0 0" size=".1 2.5 .6"/>
            <geom type="box" pos="10.1 0 0" size=".1 2.5 .6"/>
            <body name="actor" mocap="true">
              <geom type="cylinder" size="{ACTOR_RADIUS} .6"/>
            </body>
            <body name="crate" mocap="true" pos="{BOX_X} {self._box[1]} 0">
              <geom type="box" size=".5 .5 .6"/>
            </body>
            <body name="cart" pos="{START[0]} 0 0">
              <joint name="east" type="slide" axis="1 0 0"/>
              <joint name="north" type="slide" axis="0 1 0"/>
              <geom type="cylinder" size="{RADIUS} .4" mass="3"/>
            </body>
          </worldbody>
          <actuator>
            <velocity joint="east" kv="45"/>
            <velocity joint="north" kv="45"/>
          </actuator>
        </mujoco>""")
        self._data = self._mj.MjData(self._model)
        self._cart = self._model.body("cart").id
        theta = np.linspace(-np.pi, np.pi, 361, endpoint=False)
        self._dirs = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
        self._actor(0.0)
        self._mj.mj_forward(self._model, self._data)

    def _actor(self, t: float) -> None:
        y = _actor_y(t)
        self._data.mocap_pos[0] = [ACTOR_X, y, 0] if self._crossing else [-5, 0, 0]

    def set_box(self, box: tuple[float, float] | None) -> None:
        """Move or remove the crate between ticks without resetting physics or sensors."""
        if box is not None:
            x, y = box
            if any(type(v) not in (float, int) for v in box):
                raise ValueError("Expected numeric coordinates")
            if not (BOX_HALF <= x <= LENGTH - BOX_HALF and abs(y) <= WALL - BOX_HALF):
                raise ValueError("Crate outside corridor")
            if self._crossing and abs(x - ACTOR_X) <= BOX_HALF + ACTOR_RADIUS:
                raise ValueError("Crate blocks actor lane")
            if _box_distance(*self.reference().cart, box) <= RADIUS:
                raise ValueError("Crate overlaps cart")
            box = (float(x), float(y))
        self._box = box
        # Park removed geometry outside the enclosing walls and the actor parking spot.
        self._data.mocap_pos[1] = [*box, 0] if box else [-7, 0, 0]
        self._mj.mj_forward(self._model, self._data)

    def set_actor(self, enabled: bool) -> None:
        """Resume the crossing at its current simulation-time phase or remove it."""
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean")
        if enabled == self._crossing:
            return
        t = self._tick / HZ
        if enabled:
            if self._box and abs(self._box[0] - ACTOR_X) <= BOX_HALF + ACTOR_RADIUS:
                raise ValueError("Crate blocks actor lane")
            x, y = self.reference().cart
            if hypot(x - ACTOR_X, y - _actor_y(t)) <= RADIUS + ACTOR_RADIUS:
                raise ValueError("Actor overlaps cart")
        self._crossing = enabled
        self._actor(t)
        self._mj.mj_forward(self._model, self._data)

    def reference(self) -> Reference:
        x, y = map(float, self._data.xpos[self._cart, :2])
        actor = None
        gap = min(
            x,
            LENGTH - x,
            WALL - abs(y),
            _box_distance(x, y, self._box) if self._box else float("inf"),
        )
        if self._crossing:
            actor = (ACTOR_X, float(self._data.mocap_pos[0, 1]))
            gap = min(gap, hypot(x - actor[0], y - actor[1]) - ACTOR_RADIUS)
        return Reference((x, y), self._box, actor, gap - RADIUS, self._contact)

    def sense(self) -> Observation:
        origin = self._data.xpos[self._cart].copy()
        hit = np.zeros(1, np.int32)
        ranges = np.array(
            [
                self._mj.mj_ray(self._model, self._data, origin, v, None, True, self._cart, hit)
                for v in self._dirs
            ]
        )
        if np.any(ranges < 0):
            raise RuntimeError("Open boundary in closed range fixture")
        noisy = ranges + self._rng.normal(0, self._range_noise, len(ranges))
        local = self._dirs[:, :2] * np.maximum(noisy, 0)[:, None]
        if self._dropout:
            local = local[self._mask_rng.random(len(local)) >= self._dropout]
        return Observation(self._tick, self._delta.copy(), local)

    def advance(self, vx: float, vy: float) -> None:
        if not all(map(isfinite, (vx, vy))) or hypot(vx, vy) > 1.5:
            raise ValueError("Invalid planar speed")
        start = self._data.qpos.copy()
        self._data.ctrl[:] = [vx, vy]
        for sub in range(10):
            self._actor((self._tick + sub / 10) / HZ)
            self._mj.mj_step(self._model, self._data)
            self._contact |= bool(self._data.ncon)
        self._tick += 1
        self._actor(self._tick / HZ)
        self._mj.mj_forward(self._model, self._data)
        self._contact |= bool(self._data.ncon)
        self._delta = self._data.qpos - start + self._rng.normal(0, self._odom_noise, 2)
