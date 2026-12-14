from importlib import import_module

import numpy as np

from robotics_sim.geometry import capsule_geometry


def test_world_endpoints_and_snapshot() -> None:
    mujoco = import_module("mujoco")
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="1 2 3">
            <joint type="slide" axis="0 1 0"/>
            <geom type="capsule" size=".1 .5" euler="0 90 0"/>
            <geom type="sphere" size=".2" pos="0 0 1"/>
          </body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    segments, radii = capsule_geometry(model, data)
    data.qpos[0] = 1
    moved, _ = capsule_geometry(model, data)
    np.testing.assert_allclose(segments, [[[0.5, 2, 3], [1.5, 2, 3]], [[1, 2, 4], [1, 2, 4]]])
    np.testing.assert_allclose(radii, [0.1, 0.2])
    np.testing.assert_allclose(moved, segments + [0, 1, 0])
