from pathlib import Path

import h5py
import numpy as np
import pytest

from maxwell_fdtd.hdf5 import FIELD_COMPONENT_ORDER, HDF5DatasetWriter, write_hdf5_case


def test_write_hdf5_case_uses_confirmed_schema(tmp_path: Path):
    out = tmp_path / "case.h5"
    epsilon = np.ones((32, 48), dtype=np.float32)
    fields = np.zeros((6, 32, 48), dtype=np.float32)
    metadata = {
        "wavelength_um": 1.55,
        "incident_angle_deg": 0.0,
        "lens_params": {
            "lens_type": "symmetric_biconvex",
            "aperture_um": 4.0,
            "center_thickness_um": 1.2,
        },
        "simulation_params": {
            "domain_size_x_um": 12.0,
            "resolution": 20,
            "monitor_type": "full_domain",
        },
        "material_params": {"epsilon_air": 1.0, "epsilon_lens": 2.25},
        "simulation_dim": "2D",
        "polarization": "TMz",
    }

    write_hdf5_case(out, epsilon=epsilon, fields=fields, metadata=metadata)

    with h5py.File(out, "r") as h5:
        assert h5["epsilon"].shape == (1, 32, 48)
        assert h5["fields"].shape == (1, 6, 32, 48)
        assert h5["wavelength_um"][0] == np.float32(1.55)
        assert h5["incident_angle_deg"][0] == np.float32(0.0)
        assert h5.attrs["field_component_order"] == ",".join(FIELD_COMPONENT_ORDER)
        assert h5.attrs["coordinate_unit"] == "um"
        assert h5.attrs["backend"] == "meep"
        assert h5.attrs["simulation_dim"] == "2D"
        assert h5.attrs["polarization"] == "TMz"
        assert "lens_params_json" not in h5.attrs
        assert "simulation_params_json" not in h5.attrs
        assert h5["lens_params/aperture_um"].shape == (1,)
        assert h5["lens_params/aperture_um"][0] == np.float32(4.0)
        assert h5["lens_params/lens_type"].asstr()[0] == "symmetric_biconvex"
        assert h5["simulation_params/resolution"][0] == np.int32(20)
        assert h5["simulation_params/monitor_type"].asstr()[0] == "full_domain"
        assert h5["material_params/epsilon_lens"][0] == np.float32(2.25)


def _batch_metadata(case_id: int, aperture: float, wavelength: float, angle: float, epsilon: float) -> dict:
    return {
        "case_id": case_id,
        "wavelength_um": wavelength,
        "incident_angle_deg": angle,
        "lens_params": {
            "lens_type": "symmetric_biconvex",
            "aperture_um": aperture,
            "center_thickness_um": 1.2,
        },
        "simulation_params": {
            "domain_size_x_um": 12.0,
            "resolution": 20,
            "monitor_type": "full_domain",
        },
        "material_params": {"epsilon_air": 1.0, "epsilon_lens": epsilon},
        "coordinate_unit": "um",
        "simulation_dim": "2D",
        "polarization": "TMz",
    }


def test_batch_writer_appends_multiple_cases(tmp_path: Path):
    out = tmp_path / "batch.h5"
    ny, nx = 32, 48
    epsilon0 = np.ones((ny, nx), dtype=np.float32)
    fields0 = np.zeros((6, ny, nx), dtype=np.float32)
    epsilon1 = np.full((ny, nx), 2.0, dtype=np.float32)
    fields1 = np.ones((6, ny, nx), dtype=np.float32)

    with HDF5DatasetWriter(out, planned_case_count=2) as writer:
        writer.append(
            epsilon=epsilon0,
            fields=fields0,
            metadata=_batch_metadata(0, 3.5, 0.95, 0.0, 2.4964),
        )
        writer.append(
            epsilon=epsilon1,
            fields=fields1,
            metadata=_batch_metadata(1, 4.0, 1.25, 5.0, 2.4964),
        )

    with h5py.File(out, "r") as h5:
        assert h5["case_id"].shape == (2,)
        assert list(h5["case_id"][:]) == [0, 1]
        assert h5["epsilon"].shape == (2, ny, nx)
        assert h5["fields"].shape == (2, 6, ny, nx)
        assert h5["wavelength_um"].shape == (2,)
        assert h5["incident_angle_deg"].shape == (2,)
        np.testing.assert_allclose(h5["wavelength_um"][:], [0.95, 1.25])
        np.testing.assert_allclose(h5["incident_angle_deg"][:], [0.0, 5.0])
        assert h5["lens_params/aperture_um"].shape == (2,)
        np.testing.assert_allclose(h5["lens_params/aperture_um"][:], [3.5, 4.0])
        assert h5["simulation_params/resolution"].shape == (2,)
        assert h5["simulation_params/resolution"][0] == np.int32(20)
        assert h5["material_params/epsilon_lens"].shape == (2,)
        np.testing.assert_allclose(h5["material_params/epsilon_lens"][:], [2.4964, 2.4964])
        assert h5.attrs["field_component_order"] == ",".join(FIELD_COMPONENT_ORDER)
        assert h5.attrs["coordinate_unit"] == "um"
        assert h5.attrs["backend"] == "meep"
        assert h5.attrs["simulation_dim"] == "2D"
        assert h5.attrs["polarization"] == "TMz"
        assert "lens_params_json" not in h5.attrs
        assert "simulation_params_json" not in h5.attrs


def test_batch_writer_keeps_only_completed_rows_on_partial(tmp_path: Path):
    out = tmp_path / "partial.h5"
    ny, nx = 16, 24
    epsilon = np.ones((ny, nx), dtype=np.float32)
    fields = np.zeros((6, ny, nx), dtype=np.float32)

    writer = HDF5DatasetWriter(out, planned_case_count=10)
    with writer:
        writer.append(epsilon=epsilon, fields=fields, metadata=_batch_metadata(0, 3.5, 0.95, 0.0, 2.4964))

    with h5py.File(out, "r") as h5:
        assert h5["case_id"].shape == (1,)
        assert h5["epsilon"].shape == (1, ny, nx)
        assert h5["fields"].shape == (1, 6, ny, nx)


def test_batch_writer_rejects_mismatched_shapes(tmp_path: Path):
    out = tmp_path / "mismatch.h5"
    epsilon0 = np.ones((32, 48), dtype=np.float32)
    fields0 = np.zeros((6, 32, 48), dtype=np.float32)
    epsilon_bad = np.ones((32, 50), dtype=np.float32)
    fields_bad = np.zeros((6, 32, 48), dtype=np.float32)

    with HDF5DatasetWriter(out, planned_case_count=2) as writer:
        writer.append(epsilon=epsilon0, fields=fields0, metadata=_batch_metadata(0, 3.5, 0.95, 0.0, 2.4964))
        with pytest.raises(ValueError, match="epsilon"):
            writer.append(epsilon=epsilon_bad, fields=fields_bad, metadata=_batch_metadata(1, 4.0, 1.25, 5.0, 2.4964))

    with h5py.File(out, "r") as h5:
        assert h5["case_id"].shape == (1,)


def test_batch_writer_rejects_wrong_field_channels(tmp_path: Path):
    out = tmp_path / "bad_channels.h5"
    epsilon0 = np.ones((32, 48), dtype=np.float32)
    fields0 = np.zeros((6, 32, 48), dtype=np.float32)
    fields_bad = np.zeros((5, 32, 48), dtype=np.float32)

    with HDF5DatasetWriter(out, planned_case_count=2) as writer:
        writer.append(epsilon=epsilon0, fields=fields0, metadata=_batch_metadata(0, 3.5, 0.95, 0.0, 2.4964))
        with pytest.raises(ValueError, match="fields"):
            writer.append(epsilon=epsilon0, fields=fields_bad, metadata=_batch_metadata(1, 4.0, 1.25, 5.0, 2.4964))
