# tests/test_meep_backend_import.py
import importlib.util

import pytest

from maxwell_fdtd.config import load_config


@pytest.mark.skipif(importlib.util.find_spec("meep") is None, reason="PyMeep is not installed")
def test_build_simulation_returns_meep_simulation():
    import meep as mp

    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/fdtd_lens.yaml")
    simulation, monitor_box = build_simulation(config)

    assert isinstance(simulation, mp.Simulation)
    assert monitor_box.size_x_um > 0
    assert monitor_box.size_y_um > 0
