"""Headless simulation and world-space geometry."""

from .geometry import capsule_geometry
from .scenes import Frame, corridor, humanoid

__all__ = ["Frame", "capsule_geometry", "corridor", "humanoid"]
