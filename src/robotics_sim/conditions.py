"""Reset-time physics for stock Ant-v5 and Humanoid-v5 simulations."""

from importlib import import_module
from typing import Protocol

import numpy as np


class _Body(Protocol):
    id: int


class _Model(Protocol):
    nq: int
    nv: int
    nu: int
    nbody: int
    ngeom: int
    npair: int
    body_mass: np.ndarray
    body_inertia: np.ndarray
    geom_friction: np.ndarray

    def body(self, name: str) -> _Body: ...


class _Data(Protocol):
    model: _Model
    time: float


def set_conditions(
    model: _Model, data: _Data, *, friction: float = 1.0, payload: float = 0.0
) -> float:
    """Apply sliding friction and centered ballast once, before the first seeded reset.

    Pass a fresh Gymnasium model and its own data. Payload is a fraction of
    unloaded total mass. Return the added mass in kilograms. The default
    settings leave the original simulator untouched.
    """
    if type(friction) not in (float, int) or not 0.2 <= friction <= 1.5:
        raise ValueError("Expected sliding friction in [0.2, 1.5]")
    if type(payload) not in (float, int) or not 0 <= payload <= 0.25:
        raise ValueError("Expected payload fraction in [0, 0.25]")
    if friction == 1 and payload == 0:
        return 0.0

    mj = import_module("mujoco")
    if (
        not isinstance(model, mj.MjModel)
        or not isinstance(data, mj.MjData)
        or data.model is not model
    ):
        raise ValueError("Expected matching MuJoCo model and data")
    if data.time != 0:
        raise ValueError("Configure a fresh model before stepping")
    layout = model.nq, model.nv, model.nu, model.nbody, model.ngeom
    if layout not in ((15, 14, 8, 14, 14), (24, 23, 17, 14, 18)) or model.npair:
        raise ValueError("Expected the stock Ant-v5 or Humanoid-v5 model")
    torso = model.body("torso").id
    added = float(payload * mj.mj_getTotalmass(model))
    if added:
        # Ballast shares the torso's center, axes and normalized inertia.
        model.body_inertia[torso] *= 1 + added / model.body_mass[torso]
        model.body_mass[torso] += added
        mj.mj_setConst(model, data)
    # Change both sides of the contact. Equal-priority geoms use the larger
    # sliding coefficient, so changing the floor alone cannot lower friction.
    model.geom_friction[:, 0] = friction
    return added
