"""Check that the installed wheel exposes the public headers from the source tree."""

from importlib.metadata import distribution
from pathlib import Path

dist = distribution("robotics-sim")
for name in ("body_metrics.hpp", "driving.hpp", "road_sensors.hpp"):
    header = Path("include/robotics_sim") / name
    (entry,) = (item for item in dist.files or () if item.parts[-3:] == header.parts)
    installed = dist.locate_file(entry)
    if installed.read_bytes() != (Path(__file__).resolve().parents[1] / header).read_bytes():
        raise RuntimeError(f"Installed header differs from source: {installed}")
