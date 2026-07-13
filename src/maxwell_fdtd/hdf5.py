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
        if "geometry_id" in metadata and metadata["geometry_id"] is not None:
            h5.create_dataset("geometry_id", data=np.asarray([metadata["geometry_id"]], dtype=np.int64))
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


def _dtype_for(value: Any) -> np.dtype:
    if isinstance(value, str):
        return h5py.string_dtype(encoding="utf-8")
    if isinstance(value, bool):
        return np.dtype(np.bool_)
    if isinstance(value, int):
        return np.dtype(np.int32)
    return np.dtype(np.float32)


_COLUMNAR_GROUPS = ("lens_params", "simulation_params", "material_params")


class HDF5DatasetWriter:
    """一份 FDTD dataset 的可追加多 case HDF5 writer。

    在首个追加 case 时创建可 resize 的 dataset，每完成一个 case 增长一行。若 batch 中途停止，文件只保留已完成行。per-case 标量存于列式参数组；schema 级常量为文件级属性（ADR-0003）。
    """

    def __init__(self, path: str | Path, planned_case_count: int) -> None:
        self.path = Path(path)
        self.planned_case_count = planned_case_count
        self._h5: h5py.File | None = None
        self._initialized = False
        self._completed = 0

    def __enter__(self) -> "HDF5DatasetWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._h5 = h5py.File(self.path, "w")
        return self

    def __exit__(self, *exc) -> bool:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        return False

    @property
    def completed_count(self) -> int:
        return self._completed

    def append(self, *, epsilon: np.ndarray, fields: np.ndarray, metadata: dict[str, Any]) -> None:
        if self._h5 is None:
            raise RuntimeError("HDF5DatasetWriter must be used as a context manager")
        if epsilon.ndim != 2:
            raise ValueError("epsilon must have shape [Ny, Nx]")
        if not self._initialized:
            self._init_datasets(epsilon.shape, fields.shape, metadata)
        if epsilon.shape != self._epsilon_shape:
            raise ValueError(
                f"epsilon shape {epsilon.shape} does not match first case {self._epsilon_shape}"
            )
        if fields.shape != self._fields_shape:
            raise ValueError(
                f"fields shape {fields.shape} does not match first case {self._fields_shape}"
            )

        row = self._completed
        self._h5["case_id"].resize((row + 1,))
        self._h5["case_id"][row] = metadata["case_id"]
        self._h5["epsilon"].resize((row + 1, *self._epsilon_shape))
        self._h5["epsilon"][row] = epsilon.astype(np.float32)
        self._h5["fields"].resize((row + 1, *self._fields_shape))
        self._h5["fields"][row] = fields.astype(np.float32)
        self._h5["wavelength_um"].resize((row + 1,))
        self._h5["wavelength_um"][row] = metadata["wavelength_um"]
        self._h5["incident_angle_deg"].resize((row + 1,))
        self._h5["incident_angle_deg"][row] = metadata["incident_angle_deg"]
        if "geometry_id" in self._h5:
            self._h5["geometry_id"].resize((row + 1,))
            self._h5["geometry_id"][row] = metadata.get("geometry_id", row)

        for group_name in _COLUMNAR_GROUPS:
            params = metadata.get(group_name)
            if not params:
                continue
            for key, value in params.items():
                if value is None:
                    continue
                dataset = self._h5[f"{group_name}/{key}"]
                dataset.resize((row + 1,))
                dataset[row] = value

        self._h5.flush()
        self._completed += 1

    def _init_datasets(self, epsilon_shape: tuple[int, int], fields_shape: tuple[int, ...], metadata: dict[str, Any]) -> None:
        assert self._h5 is not None
        if fields_shape != (6, *epsilon_shape):
            raise ValueError("fields must have shape [6, Ny, Nx]")
        self._epsilon_shape = epsilon_shape
        self._fields_shape = fields_shape
        planned = self.planned_case_count

        self._h5.create_dataset(
            "case_id", shape=(0,), maxshape=(planned,), dtype=np.int64, compression="gzip"
        )
        self._h5.create_dataset(
            "epsilon",
            shape=(0, *epsilon_shape),
            maxshape=(planned, *epsilon_shape),
            dtype=np.float32,
            compression="gzip",
        )
        self._h5.create_dataset(
            "fields",
            shape=(0, *fields_shape),
            maxshape=(planned, *fields_shape),
            dtype=np.float32,
            compression="gzip",
        )
        self._h5.create_dataset(
            "wavelength_um", shape=(0,), maxshape=(planned,), dtype=np.float32
        )
        self._h5.create_dataset(
            "incident_angle_deg", shape=(0,), maxshape=(planned,), dtype=np.float32
        )
        if "geometry_id" in metadata and metadata["geometry_id"] is not None:
            self._h5.create_dataset(
                "geometry_id", shape=(0,), maxshape=(planned,), dtype=np.int64, compression="gzip"
            )

        for group_name in _COLUMNAR_GROUPS:
            params = metadata.get(group_name)
            if not params:
                continue
            group = self._h5.create_group(group_name)
            for key, value in params.items():
                if value is None:
                    continue
                group.create_dataset(
                    key,
                    shape=(0,),
                    maxshape=(planned,),
                    dtype=_dtype_for(value),
                    compression="gzip" if _dtype_for(value) != h5py.string_dtype(encoding="utf-8") else None,
                )

        self._h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        self._h5.attrs["coordinate_unit"] = metadata.get("coordinate_unit", "um")
        self._h5.attrs["backend"] = metadata.get("backend", "meep")
        self._h5.attrs["simulation_dim"] = metadata.get("simulation_dim", "2D")
        self._h5.attrs["polarization"] = metadata.get("polarization", "TMz")

        self._initialized = True
