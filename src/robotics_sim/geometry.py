"""World-space geometry for MuJoCo body recordings."""

from importlib import import_module
from typing import Protocol

import numpy as np


class _Model(Protocol):
    geom_type: np.ndarray
    geom_size: np.ndarray


class _Data(Protocol):
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray


def capsule_geometry(model: _Model, data: _Data) -> tuple[np.ndarray, np.ndarray]:
    """Refresh derived state and snapshot capsule endpoints and radii in metres.

    Arrays have shapes (N, 2, 3) and (N,) in model order. Spheres contribute
    zero-length segments. Other shapes, including the ground plane, are omitted.
    """
    mujoco = import_module("mujoco")

    # Integration advances qpos after computing the previous step's geometry.
    mujoco.mj_forward(model, data)
    ids = np.flatnonzero(
        np.isin(model.geom_type, [mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE])
    )
    centers = data.geom_xpos[ids]
    axes = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] * model.geom_size[ids, 1, None]
    return np.stack((centers - axes, centers + axes), axis=1), model.geom_size[ids, 0]
