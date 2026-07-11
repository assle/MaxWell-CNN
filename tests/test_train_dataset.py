from pathlib import Path

import h5py
import numpy as np
import pytest

from maxwell_train.dataset import HDF5FieldDataset, DatasetRow

FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def _write_fixture(path: Path, *, n_cases: int, ny: int = 6, nx: int = 8) -> None:
    """Write a minimal HDF5 file matching the real FDTD dataset schema (ADR-0003)."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("case_id", data=np.arange(n_cases, dtype=np.int64))
        h5.create_dataset("epsilon", data=rng.random((n_cases, ny, nx)).astype(np.float32))
        fields = rng.random((n_cases, 6, ny, nx)).astype(np.float32)
        h5.create_dataset("fields", data=fields)
        h5.create_dataset("wavelength_um", data=np.linspace(0.95, 1.55, n_cases).astype(np.float32))
        h5.create_dataset("incident_angle_deg", data=(np.arange(n_cases) * 5.0).astype(np.float32))

        lens_params = {
            "lens_type": ["symmetric_biconvex"] * n_cases,
            "aperture_um": np.linspace(3.0, 4.0, n_cases).astype(np.float32),
            "center_thickness_um": np.full(n_cases, 1.2, dtype=np.float32),
            "radius_of_curvature_um": np.full(n_cases, 4.0, dtype=np.float32),
            "lens_center_x_um": np.zeros(n_cases, dtype=np.float32),
            "lens_center_y_um": np.zeros(n_cases, dtype=np.float32),
        }
        simulation_params = {
            "domain_size_x_um": np.full(n_cases, 12.0, dtype=np.float32),
            "domain_size_y_um": np.full(n_cases, 8.0, dtype=np.float32),
            "resolution": np.full(n_cases, 20, dtype=np.int32),
            "pml_thickness_um": np.full(n_cases, 1.0, dtype=np.float32),
            "simulation_time": np.full(n_cases, 200.0, dtype=np.float32),
            "source_position_x_um": np.full(n_cases, -4.5, dtype=np.float32),
            "source_position_y_um": np.zeros(n_cases, dtype=np.float32),
            "monitor_type": ["full_domain"] * n_cases,
        }
        material_params = {
            "epsilon_air": np.full(n_cases, 1.0, dtype=np.float32),
            "epsilon_lens": np.full(n_cases, 2.25, dtype=np.float32),
        }
        for group_name, params in (
            ("lens_params", lens_params),
            ("simulation_params", simulation_params),
            ("material_params", material_params),
        ):
            group = h5.create_group(group_name)
            for key, value in params.items():
                if isinstance(value, list):
                    group.create_dataset(key, data=np.asarray(value, dtype=h5py.string_dtype(encoding="utf-8")))
                else:
                    group.create_dataset(key, data=value)

        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        h5.attrs["coordinate_unit"] = "um"
        h5.attrs["backend"] = "meep"
        h5.attrs["simulation_dim"] = "2D"
        h5.attrs["polarization"] = "TMz"


def test_dataset_reports_shapes(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=3, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)

    assert len(dataset) == 3
    assert dataset.shape == (3, 6, 8)
    assert dataset.num_cases == 3


def test_getitem_returns_raw_epsilon_fields_and_scalars(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=3, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)
    row = dataset[1]

    assert isinstance(row, DatasetRow)
    assert row.case_id == 1
    assert row.epsilon.shape == (6, 8)
    assert row.fields.shape == (6, 6, 8)
    # Raw field values must be returned untouched (no standardization here).
    with h5py.File(fixture, "r") as h5:
        np.testing.assert_array_equal(row.epsilon, h5["epsilon"][1])
        np.testing.assert_array_equal(row.fields, h5["fields"][1])
        assert row.wavelength_um == pytest.approx(float(h5["wavelength_um"][1]))
        assert row.incident_angle_deg == pytest.approx(float(h5["incident_angle_deg"][1]))


def test_field_channel_order_matches_attribute(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=2)

    dataset = HDF5FieldDataset(fixture)

    assert dataset.field_component_order == FIELD_COMPONENT_ORDER


def test_required_scalar_columns_are_readable(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=3)

    dataset = HDF5FieldDataset(fixture)

    wavelengths = [dataset[i].wavelength_um for i in range(3)]
    angles = [dataset[i].incident_angle_deg for i in range(3)]
    assert wavelengths == pytest.approx([0.95, 1.25, 1.55])
    assert angles == pytest.approx([0.0, 5.0, 10.0])


def test_row_includes_parameter_metadata(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=2)

    dataset = HDF5FieldDataset(fixture)
    row = dataset[0]

    assert row.params["lens_params"]["aperture_um"] == pytest.approx(3.0)
    assert row.params["material_params"]["epsilon_lens"] == pytest.approx(2.25)
    assert row.params["simulation_params"]["resolution"] == 20
    assert row.params["simulation_params"]["monitor_type"] == "full_domain"
    assert row.params["lens_params"]["lens_type"] == "symmetric_biconvex"


def test_all_rows_share_one_fixed_shape(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=4, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)

    for i in range(len(dataset)):
        assert dataset[i].epsilon.shape == (6, 8)
        assert dataset[i].fields.shape == (6, 6, 8)


def test_rejects_missing_epsilon(tmp_path: Path):
    fixture = tmp_path / "bad.h5"
    with h5py.File(fixture, "w") as h5:
        h5.create_dataset("fields", data=np.zeros((1, 6, 6, 8), dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)

    with pytest.raises(ValueError, match="epsilon"):
        HDF5FieldDataset(fixture)


def test_rejects_missing_fields(tmp_path: Path):
    fixture = tmp_path / "bad.h5"
    with h5py.File(fixture, "w") as h5:
        h5.create_dataset("epsilon", data=np.zeros((1, 6, 8), dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)

    with pytest.raises(ValueError, match="fields"):
        HDF5FieldDataset(fixture)


def test_rejects_wrong_field_channel_count(tmp_path: Path):
    fixture = tmp_path / "bad.h5"
    with h5py.File(fixture, "w") as h5:
        h5.create_dataset("epsilon", data=np.zeros((1, 6, 8), dtype=np.float32))
        h5.create_dataset("fields", data=np.zeros((1, 5, 6, 8), dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)

    with pytest.raises(ValueError, match="6"):
        HDF5FieldDataset(fixture)


def test_rejects_inconsistent_row_shapes(tmp_path: Path):
    fixture = tmp_path / "bad.h5"
    with h5py.File(fixture, "w") as h5:
        h5.create_dataset("epsilon", data=np.zeros((2, 6, 8), dtype=np.float32))
        # fields grid does not match epsilon grid -> not a fixed-shape dataset.
        h5.create_dataset("fields", data=np.zeros((2, 6, 7, 8), dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)

    with pytest.raises(ValueError, match="shape"):
        HDF5FieldDataset(fixture)


def test_rejects_missing_field_component_order_attr(tmp_path: Path):
    fixture = tmp_path / "bad.h5"
    _write_fixture(fixture, n_cases=1)
    # Strip the attribute to simulate a malformed file.
    with h5py.File(fixture, "a") as h5:
        del h5.attrs["field_component_order"]

    with pytest.raises(ValueError, match="field_component_order"):
        HDF5FieldDataset(fixture)


def test_loader_does_not_import_meep_backend():
    """ADR-0005: training-side loader must not import the Meep backend."""
    import ast

    import maxwell_train.dataset as dataset_module

    source = Path(dataset_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"train dataset imports meep backend: {meep_imports}"


def test_bulk_case_ids_match_per_row(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=4, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)
    per_row = np.array([dataset[i].case_id for i in range(len(dataset))], dtype=np.int64)
    np.testing.assert_array_equal(dataset.case_ids(), per_row)


def test_bulk_incident_angles_match_per_row(tmp_path: Path):
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=4, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)
    per_row = np.array(
        [dataset[i].incident_angle_deg for i in range(len(dataset))], dtype=np.float64
    )
    np.testing.assert_allclose(dataset.incident_angles(), per_row)
    # wavelengths() too, while we're here.
    per_row_wl = np.array([dataset[i].wavelength_um for i in range(len(dataset))], dtype=np.float64)
    np.testing.assert_allclose(dataset.wavelengths(), per_row_wl)


def test_read_all_rows_matches_getitem(tmp_path: Path):
    """Bulk read_all_rows must reproduce per-row __getitem__ exactly."""
    fixture = tmp_path / "ds.h5"
    _write_fixture(fixture, n_cases=4, ny=6, nx=8)

    dataset = HDF5FieldDataset(fixture)
    bulk = dataset.read_all_rows()
    assert len(bulk) == len(dataset)

    for i, row in enumerate(bulk):
        ref = dataset[i]
        assert row.case_id == ref.case_id
        assert row.wavelength_um == pytest.approx(ref.wavelength_um)
        assert row.incident_angle_deg == pytest.approx(ref.incident_angle_deg)
        np.testing.assert_array_equal(row.epsilon, ref.epsilon)
        np.testing.assert_array_equal(row.fields, ref.fields)
        # Every param value must match (covers numeric + string decoding).
        for group in ref.params:
            for key in ref.params[group]:
                assert row.params[group][key] == ref.params[group][key], (group, key)
