# tests/test_config.py
from pathlib import Path

import pytest

from maxwell_fdtd.config import load_config


def test_loads_example_config():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    assert config.simulation.dimension == "2D"
    assert config.source.polarization == "TMz"
    assert config.source.main_direction == "+x"
    assert config.source.amplitude == 1.0
    assert config.lens.lens_type == "symmetric_biconvex"
    assert config.output.field_components == ("Hx", "Hy", "Ez")


def test_rejects_geometrically_invalid_lens(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 12.0
  domain_size_y_um: 8.0
  resolution: 20
  pml_thickness_um: 1.0
  simulation_time: 200
lens:
  lens_type: symmetric_biconvex
  aperture_um: 4.0
  center_thickness_um: 0.2
  radius_of_curvature_um: 2.0
  lens_center_x_um: 0.0
  lens_center_y_um: 0.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.25
source:
  wavelength_um: 1.55
  main_direction: +x
  incident_angle_deg: 0.0
  amplitude: 1.0
  polarization: TMz
monitor:
  type: full_domain
output:
  path: data/lens_case.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="center_thickness_um"):
        load_config(bad)
