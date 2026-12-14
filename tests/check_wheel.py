"""Check that the installed wheel exposes the same public header as the source tree."""

from importlib.metadata import distribution
from pathlib import Path

header = Path("include/robotics_sim/body_metrics.hpp")
dist = distribution("robotics-sim")
(entry,) = (item for item in dist.files or () if item.parts[-3:] == header.parts)
installed = dist.locate_file(entry)
if installed.read_bytes() != (Path(__file__).resolve().parents[1] / header).read_bytes():
    raise RuntimeError(f"Installed header differs from source: {installed}")
