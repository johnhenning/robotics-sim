"""Reset-time physics for stock Ant-v5 and Humanoid-v5 simulations."""

from importlib import import_module
from itertools import permutations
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
    body_ipos: np.ndarray
    body_iquat: np.ndarray
    body_sameframe: np.ndarray
    geom_friction: np.ndarray

    def body(self, name: str) -> _Body: ...


class _Data(Protocol):
    model: _Model
    time: float


def _offset_inertia(model: _Model, torso: int, added: float, dx: float) -> None:
    """Combine two distributed masses in the torso frame using the parallel-axis theorem."""
    mj = import_module("mujoco")
    if model.body_sameframe[torso]:
        raise ValueError("Expected an independent torso inertia frame")
    mass = float(model.body_mass[torso])
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, model.body_iquat[torso])
    axes = rotation.reshape(3, 3)
    original = axes @ np.diag(model.body_inertia[torso]) @ axes.T
    reduced_mass = mass * added / (mass + added)
    tensor = original + original * (added / mass)
    tensor += reduced_mass * np.diag([0.0, dx * dx, dx * dx])

    # Match the old axis order and signs so a small shift does not flip the frame.
    values, vectors = np.linalg.eigh(tensor)
    align = axes.T @ vectors
    order = max(permutations(range(3)), key=lambda p: sum(abs(align[i, p[i]]) for i in range(3)))
    basis = vectors[:, order].copy()
    for i in range(3):
        if align[i, order[i]] < 0:
            basis[:, i] *= -1
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(basis).ravel())
    model.body_inertia[torso] = values[list(order)]
    model.body_iquat[torso] = quat
    model.body_ipos[torso, 0] += dx * (added / (mass + added))


def set_conditions(
    model: _Model,
    data: _Data,
    *,
    friction: float = 1.0,
    payload: float = 0.0,
    payload_offset_m: float = 0.0,
) -> float:
    """Apply sliding friction and torso ballast once, before the first seeded reset.

    Pass a fresh Gymnasium model and its own data. Payload is a fraction of
    unloaded total mass. Return the added mass in kilograms. The default
    settings leave the original simulator untouched. On Humanoid, an optional
    payload displacement along torso-local X in metres shifts the inertia
    and center of mass. Collision geometry stays fixed.
    """
    if type(friction) not in (float, int) or not 0.2 <= friction <= 1.5:
        raise ValueError("Expected sliding friction in [0.2, 1.5]")
    if type(payload) not in (float, int) or not 0 <= payload <= 0.25:
        raise ValueError("Expected payload fraction in [0, 0.25]")
    if type(payload_offset_m) not in (float, int) or not -0.05 <= payload_offset_m <= 0.05:
        raise ValueError("Expected payload offset in [-0.05, 0.05] m")
    if payload_offset_m and not payload:
        raise ValueError("A nonzero offset requires a payload")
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
    if payload_offset_m and model.nq != 24:
        raise ValueError("Offset payloads require Humanoid-v5")
    torso = model.body("torso").id
    added = float(payload * mj.mj_getTotalmass(model))
    if added:
        if payload_offset_m:
            _offset_inertia(model, torso, added, payload_offset_m)
        else:
            model.body_inertia[torso] *= 1 + added / model.body_mass[torso]
        model.body_mass[torso] += added
        mj.mj_setConst(model, data)
    # Change both sides of the contact. Equal-priority geoms use the larger
    # sliding coefficient, so changing the floor alone cannot lower friction.
    model.geom_friction[:, 0] = friction
    return added
