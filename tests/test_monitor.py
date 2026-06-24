# tests/test_monitor.py
import pytest

from maxwell_fdtd.config import LensConfig, MonitorConfig, SimulationConfig
from maxwell_fdtd.monitor import Box, resolve_monitor_region


SIM = SimulationConfig(
    dimension="2D",
    unit="um",
    domain_size_x_um=12.0,
    domain_size_y_um=8.0,
    resolution=20,
    pml_thickness_um=1.0,
    simulation_time=200,
)

LENS = LensConfig(
    lens_type="symmetric_biconvex",
    aperture_um=4.0,
    center_thickness_um=1.2,
    radius_of_curvature_um=4.0,
    lens_center_x_um=0.0,
    lens_center_y_um=0.0,
)


def test_full_domain_excludes_pml():
    box = resolve_monitor_region(MonitorConfig(type="full_domain"), SIM, LENS)

    assert box == Box(x_min_um=-5.0, x_max_um=5.0, y_min_um=-3.0, y_max_um=3.0)


def test_after_lens_starts_to_right_of_lens():
    box = resolve_monitor_region(MonitorConfig(type="after_lens", margin_um=0.2), SIM, LENS)

    assert box.x_min_um > 0.6
    assert box.x_max_um == 5.0


def test_custom_box_uses_explicit_bounds():
    box = resolve_monitor_region(
        MonitorConfig(type="custom_box", x_min_um=1.0, x_max_um=3.0, y_min_um=-1.0, y_max_um=1.0),
        SIM,
        LENS,
    )

    assert box == Box(x_min_um=1.0, x_max_um=3.0, y_min_um=-1.0, y_max_um=1.0)


def test_rejects_custom_box_outside_non_pml_domain():
    with pytest.raises(ValueError, match="inside non-PML"):
        resolve_monitor_region(
            MonitorConfig(type="custom_box", x_min_um=-6.0, x_max_um=2.0, y_min_um=-1.0, y_max_um=1.0),
            SIM,
            LENS,
        )
