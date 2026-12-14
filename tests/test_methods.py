import json

import pytest

from robotics_sim.methods import methods


def test_policies() -> None:
    direct, brake, detour = methods()
    blocked = direct.run(41, {})
    assert blocked["metrics"]["contact"] == 1
    stopped = brake.run(41, {})
    assert stopped["steps"] == stopped["ticks"]
    assert stopped["metrics"]["contact"] == stopped["metrics"]["reached"] == 0
    assert stopped["metrics"]["min_clearance_m"] > 0
    success = detour.run(41, {})
    json.dumps(success, allow_nan=False)
    assert success["metrics"]["reached"] == 1
    assert direct.run(41, {"changed": False})["metrics"]["reached"] == 1


def test_seeded_sensors() -> None:
    direct, brake, _ = methods()
    options = {"ticks": 30, "crossing": True, "dropout": 1}
    result = direct.run(2, options)
    assert result == direct.run(2, options)
    assert result != direct.run(3, options)
    assert brake.run(2, options)["metrics"]["path_m"] == 0


def test_bad_config() -> None:
    for config in ({"unknown": 1}, {"ticks": True}, {"changed": 1}, {"dropout": 1.1}):
        with pytest.raises(ValueError):
            methods()[0].run(41, config)
