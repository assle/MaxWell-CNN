# tests/test_hdf5_schema.py
from pathlib import Path

import h5py
import numpy as np

from maxwell_fdtd.hdf5 import FIELD_COMPONENT_ORDER, write_hdf5_case


def test_write_hdf5_case_uses_confirmed_schema(tmp_path: Path):
    out = tmp_path / "case.h5"
    epsilon = np.ones((32, 48), dtype=np.float32)
    fields = np.zeros((6, 32, 48), dtype=np.float32)
    metadata = {
        "wavelength_um": 1.55,
        "incident_angle_deg": 0.0,
        "lens_params": {"aperture_um": 4.0},
        "simulation_params": {"resolution": 20},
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
