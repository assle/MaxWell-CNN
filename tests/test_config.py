from pathlib import Path
from dataclasses import fields

import pytest

from maxwell_fdtd.config import LensConfig, SimulationConfig, SourceConfig, load_config, resolved_source_position_x_um


def test_loads_example_config():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    assert config.simulation.dimension == "2D"
    assert config.source.polarization == "TMz"
    assert config.source.main_direction == "+x"
    assert config.source.amplitude == 1.0
    assert resolved_source_position_x_um(config) == pytest.approx(-4.5)
    assert config.lens.lens_type == "symmetric_biconvex"
    assert config.output.field_components == ("Hx", "Hy", "Ez")


def test_core_config_fields_have_schema_descriptions():
    described = {
        SimulationConfig: {"domain_size_x_um", "resolution", "pml_thickness_um", "simulation_time"},
        LensConfig: {"aperture_um", "center_thickness_um", "radius_of_curvature_um"},
        SourceConfig: {"wavelength_um", "incident_angle_deg", "source_position_x_um"},
    }

    for config_type, field_names in described.items():
        by_name = {field.name: field for field in fields(config_type)}
        for field_name in field_names:
            assert by_name[field_name].metadata["description"]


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


def test_rejects_lens_overlapping_pml(tmp_path):
    bad = tmp_path / "bad_lens_placement.yaml"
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
  aperture_um: 6.5
  center_thickness_um: 1.2
  radius_of_curvature_um: 20.0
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

    with pytest.raises(ValueError, match="full lens extent"):
        load_config(bad)


def test_rejects_source_not_left_of_lens(tmp_path):
    bad = tmp_path / "bad_source.yaml"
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
  center_thickness_um: 1.2
  radius_of_curvature_um: 4.0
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
  source_position_x_um: 1.0
monitor:
  type: full_domain
output:
  path: data/lens_case.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="left of the lens"):
        load_config(bad)
