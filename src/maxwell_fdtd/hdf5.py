from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def write_hdf5_case(
    path: str | Path,
    *,
    epsilon: np.ndarray,
    fields: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    if epsilon.ndim != 2:
        raise ValueError("epsilon must have shape [Ny, Nx]")
    if fields.shape != (6, *epsilon.shape):
        raise ValueError("fields must have shape [6, Ny, Nx]")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("epsilon", data=epsilon[np.newaxis].astype(np.float32), compression="gzip")
        h5.create_dataset("fields", data=fields[np.newaxis].astype(np.float32), compression="gzip")
        h5.create_dataset("wavelength_um", data=np.asarray([metadata["wavelength_um"]], dtype=np.float32))
        h5.create_dataset("incident_angle_deg", data=np.asarray([metadata["incident_angle_deg"]], dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        h5.attrs["coordinate_unit"] = "um"
        h5.attrs["backend"] = "meep"
        h5.attrs["lens_params_json"] = json.dumps(metadata["lens_params"], sort_keys=True)
        h5.attrs["simulation_params_json"] = json.dumps(metadata["simulation_params"], sort_keys=True)
