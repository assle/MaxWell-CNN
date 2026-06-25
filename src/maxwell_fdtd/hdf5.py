from __future__ import annotations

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
        h5.attrs["coordinate_unit"] = metadata.get("coordinate_unit", "um")
        h5.attrs["backend"] = metadata.get("backend", "meep")
        h5.attrs["simulation_dim"] = metadata.get("simulation_dim", "2D")
        h5.attrs["polarization"] = metadata.get("polarization", "TMz")
        _write_columnar_group(h5, "lens_params", metadata["lens_params"])
        _write_columnar_group(h5, "simulation_params", metadata["simulation_params"])
        if "material_params" in metadata:
            _write_columnar_group(h5, "material_params", metadata["material_params"])


def _write_columnar_group(h5: h5py.File, name: str, params: dict[str, Any]) -> None:
    group = h5.create_group(name)
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, str):
            group.create_dataset(key, data=np.asarray([value], dtype=h5py.string_dtype(encoding="utf-8")))
        elif isinstance(value, bool):
            group.create_dataset(key, data=np.asarray([value], dtype=np.bool_))
        elif isinstance(value, int):
            group.create_dataset(key, data=np.asarray([value], dtype=np.int32))
        else:
            group.create_dataset(key, data=np.asarray([value], dtype=np.float32))
