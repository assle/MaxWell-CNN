"""定形 FDTD 数据集的 HDF5 训练侧加载器。

逐行读取 FDTD 生成侧产出的多 case HDF5 文件（ADR-0003），每次返回一行：
原始 epsilon、原始稳态复数场、按 case 的标量参数。场值原样返回，保持 FDTD
原始尺度；通道标准化是训练侧单独的职责。

训练代码位于与 FDTD 生成分离的模块边界之后（ADR-0005）；本模块仅依赖
h5py + NumPy + 标准库，不得 import Meep 后端。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from maxwell_train.fields import NUM_FIELD_CHANNELS


@dataclass(frozen=True)
class DatasetRow:
    """从 HDF5 数据集读出的一条 simulation case，保持 FDTD 原始尺度。"""

    case_id: int
    epsilon: np.ndarray  # [Ny, Nx]
    fields: np.ndarray  # [6, Ny, Nx]
    wavelength_um: float
    incident_angle_deg: float
    params: dict[str, dict[str, Any]]
    geometry_id: int | None = None


# HDF5 文件中按 case 列式存储的参数组（ADR-0003）。
_PARAM_GROUPS = ("lens_params", "simulation_params", "material_params")


class HDF5FieldDataset:
    """对定形 FDTD HDF5 数据集的随机访问视图。

    文件以只读方式打开并在对象生命周期内保持打开，以便低成本按下标取行。
    ``len(dataset)`` 为已完成 case 数；``dataset[i]`` 返回第 i 个 case，其
    ``case_id``、``epsilon``、``fields`` 与各列式参数对齐。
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
        # (num_cases, Ny, Nx) -- 本数据集唯一的定形张量形状。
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
        geometry_id = (
            int(self._h5["geometry_id"][index]) if "geometry_id" in self._h5 else None
        )

        params = self._read_params(index)
        return DatasetRow(
            case_id=case_id,
            epsilon=epsilon,
            fields=fields,
            wavelength_um=wavelength_um,
            incident_angle_deg=incident_angle_deg,
            params=params,
            geometry_id=geometry_id,
        )

    def case_ids(self) -> np.ndarray:
        """全部 case_id 的一次性 1D 读取（避免逐行 slab 读）。"""
        if "case_id" in self._h5:
            return np.asarray(self._h5["case_id"][:])
        return np.arange(self._num_cases, dtype=np.int64)

    def incident_angles(self) -> np.ndarray:
        """全部 incident_angle_deg 的一次性 1D 读取。"""
        return np.asarray(self._h5["incident_angle_deg"][:])

    def geometry_ids(self) -> np.ndarray | None:
        """全部 geometry_id 的一次性 1D 读取；不存在时返回 None。"""
        if "geometry_id" in self._h5:
            return np.asarray(self._h5["geometry_id"][:])
        return None

    def wavelengths(self) -> np.ndarray:
        """全部 wavelength_um 的一次性 1D 读取。"""
        return np.asarray(self._h5["wavelength_um"][:])

    def read_all_rows(self) -> list[DatasetRow]:
        """一次性批量读取全部 simulation case（单次高效 HDF5 pass）。

        与反复调用 ``__getitem__``（每次小 slab 读、在 HDF5 分块存储下极慢）不同，
        本方法把 epsilon/fields/参数各读一次到内存，再构造 DatasetRow。返回顺序为
        存储（行索引）顺序。各 DatasetRow 的 epsilon/fields 是批量数组的视图，
        调用方在不再需要时应释放本方法返回的列表以回收底层内存。
        """
        n = self._num_cases
        epsilons = self._h5["epsilon"][:]
        fields = self._h5["fields"][:]
        wavelengths = self._h5["wavelength_um"][:]
        angles = self._h5["incident_angle_deg"][:]
        case_ids_arr = (
            self._h5["case_id"][:] if "case_id" in self._h5 else np.arange(n, dtype=np.int64)
        )
        geometry_ids_arr = (
            self._h5["geometry_id"][:] if "geometry_id" in self._h5 else None
        )
        params_bulk = self._read_all_params_bulk()

        rows: list[DatasetRow] = []
        for i in range(n):
            rows.append(
                DatasetRow(
                    case_id=int(case_ids_arr[i]),
                    epsilon=epsilons[i],
                    fields=fields[i],
                    wavelength_um=float(wavelengths[i]),
                    incident_angle_deg=float(angles[i]),
                    params=self._params_row_from_bulk(params_bulk, i),
                    geometry_id=(
                        int(geometry_ids_arr[i]) if geometry_ids_arr is not None else None
                    ),
                )
            )
        return rows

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
        if fields_shape[1] != NUM_FIELD_CHANNELS:
            raise ValueError(
                f"/fields must have exactly {NUM_FIELD_CHANNELS} channels; "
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

        # 所有行必须共享同一导出网格 -- 上面已做结构性校验
        # （单个 HDF5 dataset 只有一个定形元素形状），per-row 网格为 (ny, nx)。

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

    def _read_all_params_bulk(self) -> dict[str, dict[str, np.ndarray]]:
        """把每个 per-case 参数列一次性读为 1D 数组（供 read_all_rows 批量构造）。"""
        out: dict[str, dict[str, np.ndarray]] = {}
        for group_name in _PARAM_GROUPS:
            group = self._h5.get(group_name)
            if group is None:
                continue
            section: dict[str, np.ndarray] = {}
            for key in group.keys():
                section[key] = group[key][:]
            out[group_name] = section
        return out

    @staticmethod
    def _params_row_from_bulk(
        bulk: dict[str, dict[str, np.ndarray]], index: int
    ) -> dict[str, dict[str, Any]]:
        """从批量参数数组取第 index 行，语义与 _read_params 一致（解码字符串、标量化）。"""
        params: dict[str, dict[str, Any]] = {}
        for group_name, section in bulk.items():
            row_section: dict[str, Any] = {}
            for key, arr in section.items():
                value = arr[index]
                if h5py.check_string_dtype(arr.dtype) is not None:
                    value = value.decode("utf-8") if isinstance(value, bytes) else value
                else:
                    value = value.item() if hasattr(value, "item") else value
                row_section[key] = value
            params[group_name] = row_section
        return params
