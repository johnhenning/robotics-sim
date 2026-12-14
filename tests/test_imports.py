"""Check the public namespace in a fresh process before any simulation starts."""

import subprocess
import sys

import robotics_sim as sim
from robotics_sim import geometry, scenes


def test_public_api() -> None:
    assert sim.Frame is scenes.Frame
    assert sim.corridor is scenes.corridor
    assert sim.humanoid is scenes.humanoid
    assert sim.capsule_geometry is geometry.capsule_geometry


def test_lazy_backends() -> None:
    subprocess.run([sys.executable, __file__], check=True)


if __name__ == "__main__":
    assert not {"gymnasium", "gymnasium_robotics", "mujoco"}.intersection(sys.modules)
