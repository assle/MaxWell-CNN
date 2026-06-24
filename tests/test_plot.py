# tests/test_plot.py
from pathlib import Path

import numpy as np

from maxwell_fdtd.hdf5 import write_hdf5_case
from maxwell_fdtd.plot import save_hdf5_preview


def test_save_hdf5_preview_writes_png(tmp_path: Path):
    h5_path = tmp_path / "case.h5"
    png_path = tmp_path / "preview.png"
    write_hdf5_case(
        h5_path,
        epsilon=np.ones((16, 20), dtype=np.float32),
        fields=np.zeros((6, 16, 20), dtype=np.float32),
        metadata={
            "wavelength_um": 1.55,
            "incident_angle_deg": 0.0,
            "lens_params": {"aperture_um": 4.0},
            "simulation_params": {"resolution": 20},
        },
    )

    save_hdf5_preview(h5_path, png_path)

    assert png_path.exists()
