import subprocess
import sys
from pathlib import Path

from maxwell_fdtd.config import load_config
from maxwell_fdtd.generate import metadata_for_config


def test_generate_help_runs():
    result = subprocess.run(
        [sys.executable, "-m", "maxwell_fdtd.generate", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--config" in result.stdout


def test_metadata_for_config_single_case_has_semantic_fields():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    metadata = metadata_for_config(config)

    for key in (
        "wavelength_um",
        "incident_angle_deg",
        "lens_params",
        "simulation_params",
        "material_params",
        "coordinate_unit",
        "simulation_dim",
        "polarization",
    ):
        assert key in metadata
    assert "case_id" not in metadata


def test_metadata_for_config_batch_case_includes_case_id():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    metadata = metadata_for_config(config, case_id=7)

    assert metadata["case_id"] == 7
    for key in (
        "wavelength_um",
        "incident_angle_deg",
        "lens_params",
        "simulation_params",
        "material_params",
        "coordinate_unit",
        "simulation_dim",
        "polarization",
    ):
        assert key in metadata


def test_single_case_and_batch_metadata_share_semantic_fields():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    single = metadata_for_config(config)
    batch = metadata_for_config(config, case_id=0)

    shared = {
        "wavelength_um",
        "incident_angle_deg",
        "lens_params",
        "simulation_params",
        "material_params",
        "coordinate_unit",
        "simulation_dim",
        "polarization",
    }
    assert shared.issubset(single.keys())
    assert shared.issubset(batch.keys())
    assert single["wavelength_um"] == batch["wavelength_um"]
