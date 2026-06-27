"""Non-Meep regression test protecting trusted single-case Meep construction.

This is a boundary test (ADR-0004): parameter-sweep batch work must not alter the
single-case Meep simulation-construction semantics. It injects a fake ``meep``
module so ``build_simulation`` can run without PyMeep installed, then asserts the
construction contract that the trusted path guarantees.

Meep 1.33 does not accept an ``mp.material_function`` instance as a Block material
(it raises "Expected a Medium, a Material Grid, a function, or a filename" at
structure init). The runnable, version-tolerant construction is a plain
``epsilon_func`` with ``geometry=[]`` and an air ``default_material``. This test
pins that contract so batch work cannot silently change it. See ADR-0004 for the
known material_function/epsilon_func divergence.
"""
from __future__ import annotations

import sys
import types

import pytest

from maxwell_fdtd.config import load_config


class _FakeVector3:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


class _FakeMedium:
    def __init__(self, *, epsilon: float) -> None:
        self.epsilon = epsilon


class _FakePML:
    def __init__(self, thickness: float) -> None:
        self.thickness = thickness


class _FakeContinuousSource:
    def __init__(self, *, frequency: float) -> None:
        self.frequency = frequency


class _FakeSource:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _FakeSimulation:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _install_fake_meep() -> types.ModuleType:
    fake = types.ModuleType("meep")
    fake.Vector3 = _FakeVector3
    fake.Medium = _FakeMedium
    fake.PML = _FakePML
    fake.ContinuousSource = _FakeContinuousSource
    fake.Source = _FakeSource
    fake.Simulation = _FakeSimulation
    fake.Ez = "Ez"
    fake.inf = float("inf")
    sys.modules["meep"] = fake
    return fake


@pytest.fixture
def fake_meep():
    _install_fake_meep()
    yield
    sys.modules.pop("meep", None)


def test_build_simulation_uses_epsilon_func_and_empty_geometry(fake_meep):
    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/fdtd_lens.yaml")
    simulation, monitor_box = build_simulation(config)

    assert isinstance(simulation, _FakeSimulation)
    assert monitor_box.size_x_um > 0
    assert monitor_box.size_y_um > 0

    # The runnable construction: no Block geometry, an epsilon_func sampled
    # everywhere, and a plain air default_material fallback.
    assert simulation.kwargs["geometry"] == []
    assert callable(simulation.kwargs["epsilon_func"])
    assert simulation.kwargs["default_material"].epsilon == config.materials.epsilon_air

    # No material_function is constructed; the lens profile lives in epsilon_func.
    assert "material_function" not in simulation.kwargs

    # The epsilon function returns epsilon_lens at the lens center and epsilon_air
    # far outside the lens aperture.
    epsilon_func = simulation.kwargs["epsilon_func"]
    lens_center = _FakeVector3(config.lens.lens_center_x_um, config.lens.lens_center_y_um, 0.0)
    far_outside = _FakeVector3(config.lens.lens_center_x_um, config.lens.lens_center_y_um + 100.0, 0.0)
    assert epsilon_func(lens_center) == config.materials.epsilon_lens
    assert epsilon_func(far_outside) == config.materials.epsilon_air
