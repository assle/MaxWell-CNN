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
