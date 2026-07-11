"""导出场通道的训练侧标准化。

标准化是对每个导出场通道用数据集级统计量做的可逆、仅用于训练的缩放。
它 **不** 改写 HDF5 场值：原始场保持 FDTD 原始尺度（CONTEXT.md: Training-side
channel standardization）。standardizer 只持有内存中的 mean/std 数组以及
正向 / 逆向变换。

统计量是数据集级、按通道（非按样本）的：六个场通道各有自己的 mean 与 std，
在数据集全部样本和网格点上计算。物理残差模块可调用 ``inverse_transform``
把模型标准化后的预测还原到 FDTD 原始尺度，再代入 Maxwell 方程。

本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from maxwell_train.fields import FIELD_COMPONENT_ORDER, NUM_FIELD_CHANNELS

# 除以 std 前加一个下限，使零方差（常数）通道标准化为 0 而非 NaN/Inf；
# 相对真实场尺度取得很小；因 inverse_transform 会乘回，可逆性精确成立。
_STD_FLOOR = 1e-12


def _as_fields_array(source: Any) -> np.ndarray:
    """把场数组或类 dataset 对象归一成 [N, 6, Ny, Nx] 数组。"""
    if isinstance(source, np.ndarray):
        return source

    # 类 dataset：支持 __len__ 与 __getitem__，返回带 .fields 属性的对象。
    try:
        n = len(source)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            "fit() expects a fields array [N, 6, Ny, Nx] or a dataset-like object "
            "supporting __len__/__getitem__"
        ) from exc

    rows = [np.asarray(source[i].fields) for i in range(n)]
    if not rows:
        raise ValueError("cannot fit a standardizer on an empty dataset")
    return np.stack(rows, axis=0)


@dataclass(frozen=True)
class FieldChannelStandardizer:
    """6 个导出场通道的可逆、按通道 standardizer。"""

    mean: np.ndarray  # [6]
    std: np.ndarray  # [6]
    field_component_order: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        if mean.ndim != 1 or std.ndim != 1:
            raise ValueError(
                f"mean/std must be 1-D; got {mean.shape} and {std.shape}"
            )
        if mean.shape != std.shape:
            raise ValueError(
                f"mean and std must have the same length; got {mean.shape} and {std.shape}"
            )
        num_channels = int(mean.shape[0])
        if self.field_component_order is not None:
            order = tuple(self.field_component_order)
            if len(order) != num_channels:
                raise ValueError(
                    f"field_component_order has {len(order)} entries but mean/std "
                    f"have {num_channels}"
                )
        elif num_channels == NUM_FIELD_CHANNELS:
            order = FIELD_COMPONENT_ORDER
        else:
            order = tuple(f"ch{i}" for i in range(num_channels))
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "field_component_order", order)

    @property
    def num_channels(self) -> int:
        """被标准化的通道数（由 mean/std 长度决定）。"""
        return int(self.mean.shape[0])

    @classmethod
    def fit(cls, source: Any, *, field_component_order: tuple[str, ...] | None = None) -> "FieldChannelStandardizer":
        """从 fields [N, 6, Ny, Nx] 拟合数据集级、按通道的 mean/std。

        ``source`` 可以是 NumPy 数组，或支持 ``__len__``/``__getitem__`` 且每个
        元素有 ``.fields`` 属性的类 dataset 对象（如
        :class:`~maxwell_train.dataset.HDF5FieldDataset`）。
        """
        fields = _as_fields_array(source)
        if fields.ndim != 4:
            raise ValueError(
                f"fields must have shape [N, C, Ny, Nx]; got {fields.shape}"
            )
        num_channels = int(fields.shape[1])

        # 按通道在全部样本和网格点上统计：展开空间轴与 case 轴，保留通道轴。
        per_channel = fields.reshape(fields.shape[0], num_channels, -1)
        mean = per_channel.mean(axis=(0, 2))
        std = per_channel.std(axis=(0, 2))
        return cls(mean=mean, std=std, field_component_order=field_component_order)

    def transform(self, fields: np.ndarray) -> np.ndarray:
        """对场做标准化（不修改原数组，返回新数组）。

        接受任意前导 batch 形状，如 ``[N, 6, Ny, Nx]`` 或 ``[6, Ny, Nx]``。
        """
        fields = np.asarray(fields, dtype=np.float32)
        if fields.shape[-3] != self.num_channels:
            raise ValueError(
                f"fields channel axis must be {self.num_channels}; got {fields.shape}"
            )
        mean = self.mean.reshape(*([1] * (fields.ndim - 3)), self.num_channels, 1, 1)
        std = self.std.reshape(*([1] * (fields.ndim - 3)), self.num_channels, 1, 1)
        return (fields - mean) / (std + _STD_FLOOR)

    def inverse_transform(self, fields: np.ndarray) -> np.ndarray:
        """把标准化后的场还原回 FDTD 原始尺度。

        物理残差代码用此方法把模型预测去标准化，再代入 Maxwell 方程。
        """
        fields = np.asarray(fields, dtype=np.float32)
        if fields.shape[-3] != self.num_channels:
            raise ValueError(
                f"fields channel axis must be {self.num_channels}; got {fields.shape}"
            )
        mean = self.mean.reshape(*([1] * (fields.ndim - 3)), self.num_channels, 1, 1)
        std = self.std.reshape(*([1] * (fields.ndim - 3)), self.num_channels, 1, 1)
        return fields * (std + _STD_FLOOR) + mean

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 兼容的 dict，用于 checkpoint/metrics 产物。"""
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "field_component_order": list(self.field_component_order),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldChannelStandardizer":
        order = data.get("field_component_order")
        order = tuple(order) if order is not None else None
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
        if mean.ndim != 1 or mean.shape != std.shape:
            raise ValueError(
                f"mean/std must be 1-D and same length; got {mean.shape} and {std.shape}"
            )
        return cls(mean=mean, std=std, field_component_order=order)
