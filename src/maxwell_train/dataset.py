"""HDF5 training-dataset loader for fixed-shape FDTD datasets.

Reads a multi-case HDF5 file produced by the FDTD generation side (ADR-0003) and
exposes one row at a time as raw epsilon, raw steady-state complex fields, and
per-case scalar parameters. Field values are returned untouched in their original
FDTD scale; channel standardization is a separate training-side concern.

Training code lives behind a separate module boundary from FDTD generation
(ADR-0005); this module only depends on h5py + NumPy + stdlib and must not
import the Meep backend.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


# The stable HDF5 field-channel contract (CONTEXT.md: Field channel order).
_EXPECTED_FIELD_CHANNEL_COUNT = 6


@dataclass(frozen=True)
class DatasetRow:
    """One simulation case read from the HDF5 dataset, in raw FDTD scale."""

    case_id: int
    epsilon: np.ndarray  # [Ny, Nx]
    fields: np.ndarray  # [6, Ny, Nx]
    wavelength_um: float
    incident_angle_deg: float
    params: dict[str, dict[str, Any]]


# Columnar parameter groups stored per-case in the HDF5 file (ADR-0003).
_PARAM_GROUPS = ("lens_params", "simulation_params", "material_params")


class HDF5FieldDataset:
    """Random-access view over a fixed-shape FDTD HDF5 dataset.

    The file is opened read-only and kept open for the lifetime of the object so
    rows can be indexed cheaply. ``len(dataset)`` is the number of completed
    cases; ``dataset[i]`` returns the i-th case aligned across ``case_id``,
    ``epsilon``, ``fields``, and every columnar parameter.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._h5 = h5py.File(self._path, "r")
        try:
            self._validate_layout()
        except Exception:
            self._h5.close()
            raise

        self._field_component_order = tuple(
            self._h5.attrs["field_component_order"].split(",")
        )
        epsilon_shape = self._h5["epsilon"].shape  # [N, Ny, Nx]
        self._num_cases = int(epsilon_shape[0])
        self._ny = int(epsilon_shape[1])
        self._nx = int(epsilon_shape[2])

    @property
    def num_cases(self) -> int:
        return self._num_cases

    @property
    def shape(self) -> tuple[int, int, int]:
        # (num_cases, Ny, Nx) — the single fixed tensor shape for this dataset.
        return (self._num_cases, self._ny, self._nx)

    @property
    def field_component_order(self) -> tuple[str, ...]:
        return self._field_component_order

    def __len__(self) -> int:
        return self._num_cases

    def __getitem__(self, index: int) -> DatasetRow:
        if not -self._num_cases <= index < self._num_cases:
            raise IndexError(index)
        index = index % self._num_cases

        epsilon = np.asarray(self._h5["epsilon"][index])
        fields = np.asarray(self._h5["fields"][index])
        wavelength_um = float(self._h5["wavelength_um"][index])
        incident_angle_deg = float(self._h5["incident_angle_deg"][index])
        case_id = int(self._h5["case_id"][index]) if "case_id" in self._h5 else index

        params = self._read_params(index)
        return DatasetRow(
            case_id=case_id,
            epsilon=epsilon,
            fields=fields,
            wavelength_um=wavelength_um,
            incident_angle_deg=incident_angle_deg,
            params=params,
        )

    def close(self) -> None:
        self._h5.close()

    def __enter__(self) -> "HDF5FieldDataset":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    def _validate_layout(self) -> None:
        if "epsilon" not in self._h5:
            raise ValueError(f"HDF5 dataset {self._path} is missing /epsilon")
        if "fields" not in self._h5:
            raise ValueError(f"HDF5 dataset {self._path} is missing /fields")

        epsilon_shape = self._h5["epsilon"].shape
        fields_shape = self._h5["fields"].shape

        if len(epsilon_shape) != 3:
            raise ValueError(
                f"/epsilon must have shape [N, Ny, Nx]; got {epsilon_shape}"
            )
        if len(fields_shape) != 4:
            raise ValueError(
                f"/fields must have shape [N, 6, Ny, Nx]; got {fields_shape}"
            )
        if fields_shape[1] != _EXPECTED_FIELD_CHANNEL_COUNT:
            raise ValueError(
                f"/fields must have exactly {_EXPECTED_FIELD_CHANNEL_COUNT} channels; "
                f"got {fields_shape[1]}"
            )

        n, ny, nx = epsilon_shape
        if fields_shape[0] != n or fields_shape[2] != ny or fields_shape[3] != nx:
            raise ValueError(
                "epsilon and fields must share one fixed [N, Ny, Nx] shape; "
                f"got epsilon {epsilon_shape} vs fields {fields_shape}"
            )
        if n == 0:
            raise ValueError("HDF5 dataset has zero cases")

        # All rows must share the same exported grid — verified structurally above
        # (a single HDF5 dataset has one fixed element shape), and the per-row
        # grid is (ny, nx).

        if "wavelength_um" not in self._h5:
            raise ValueError("HDF5 dataset is missing /wavelength_um")
        if "incident_angle_deg" not in self._h5:
            raise ValueError("HDF5 dataset is missing /incident_angle_deg")

        if "field_component_order" not in self._h5.attrs:
            raise ValueError(
                "HDF5 dataset is missing the field_component_order attribute"
            )

    def _read_params(self, index: int) -> dict[str, dict[str, Any]]:
        params: dict[str, dict[str, Any]] = {}
        for group_name in _PARAM_GROUPS:
            group = self._h5.get(group_name)
            if group is None:
                continue
            section: dict[str, Any] = {}
            for key in group.keys():
                dataset = group[key]
                value = dataset[index]
                if h5py.check_string_dtype(dataset.dtype) is not None:
                    value = value.decode("utf-8") if isinstance(value, bytes) else value
                else:
                    value = value.item() if hasattr(value, "item") else value
                section[key] = value
            params[group_name] = section
        return params
