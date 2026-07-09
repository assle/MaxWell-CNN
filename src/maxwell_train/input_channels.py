"""第一版替代模型的输入通道构造。

从原始 HDF5 行为每条 simulation case 构造 ``[C, Ny, Nx]`` 输入张量。第一版
通道集合固定（CONTEXT.md: incident-angle input encoding、incident field prior）：
epsilon、wavelength、sin/cos 入射角常量图，以及可选的入射平面波
``Ez``/``Hx``/``Hy`` 先验。

所有量保持在 FDTD 数据集的归一化训练单位（CONTEXT.md: Normalized training
units）：微米坐标、Meep 风格 ``f = 1/lambda`` 频率、相对介电常数，不做 SI 换算。
本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from maxwell_train.config import SUPPORTED_INPUT_CHANNELS
from maxwell_train.dataset import DatasetRow


def _sim_param(row: DatasetRow, key: str, default: float | None = None) -> float:
    value = row.params["simulation_params"].get(key, default)
    if value is None:
        raise ValueError(f"simulation_params missing required key {key!r}")
    return float(value)


def monitor_grid(row: DatasetRow) -> tuple[np.ndarray, np.ndarray]:
    """返回导出的 monitor 网格坐标（微米）。

    第一版数据集导出 ``full_domain`` monitor：以域原点为中心的非 PML 矩形。
    采样为格点中心，间距 ``dx = dy = 1/resolution`` 微米，因此导出
    ``[Ny, Nx]`` 数组的轴 0（``y``）与轴 1（``x``）对应这些坐标向量。
    """
    sim = row.params["simulation_params"]
    resolution = float(sim["resolution"])

    nx = row.epsilon.shape[1]
    ny = row.epsilon.shape[0]
    dx = 1.0 / resolution
    dy = 1.0 / resolution

    # 导出网格是以原点为中心的非 PML 矩形，按 Meep 分辨率间距 ``dx = dy = 1/resolution``
    # 采样。Meep 可能给存储数组补一圈边界格点，因此按间距 ``dx`` 把 ``nx``/``ny`` 个
    # 采样关于原点居中，而不是用采样数反推跨度；这样网格关于域原点对称（域中心坐标）。
    x_um = ((np.arange(nx, dtype=np.float32) - (nx - 1) / 2.0) * dx)
    y_um = ((np.arange(ny, dtype=np.float32) - (ny - 1) / 2.0) * dy)
    return x_um, y_um


def incident_ez_prior(row: DatasetRow) -> tuple[np.ndarray, np.ndarray]:
    """monitor 区域上的背景入射 ``Ez`` 平面波先验。

    入射波是从光源平面 ``x = source_position_x_um`` 发射的单位振幅 TMz 平面波，
    沿波矢 ``k = k0 (cos theta, sin theta)`` 传播，其中 ``theta`` 是从 ``+x`` 朝
    ``+y`` 量度的入射角（CONTEXT.md: Incident angle）。在背景空气介质中
    ``k0 = 2*pi / wavelength_um``（epsilon_air = 1.0）。相位参考取在光源平面，
    因此先验在该平面相位恒定：

        Ez_inc(x, y) = exp(i k0 (cos(theta) (x - x_src) + sin(theta) y))

    返回两个 ``(Ny, Nx)`` float32 实数图：(real, imag)，与 ``epsilon``/``fields``
    的 monitor 网格对齐。
    """
    x_um, y_um = monitor_grid(row)
    theta = math.radians(row.incident_angle_deg)
    k0 = 2.0 * math.pi / row.wavelength_um
    x_src = _sim_param(row, "source_position_x_um")

    phase = k0 * (
        math.cos(theta) * (x_um[np.newaxis, :] - x_src)
        + math.sin(theta) * y_um[:, np.newaxis]
    )
    ez = np.exp(1j * phase).astype(np.complex64)
    return np.ascontiguousarray(ez.real, dtype=np.float32), np.ascontiguousarray(ez.imag, dtype=np.float32)


def incident_field_prior(row: DatasetRow) -> dict[str, np.ndarray]:
    """``Ez``、``Hx``、``Hy`` 的背景入射 TMz 平面波先验。

    采用与 Maxwell curl residual 相同的 ``exp(-i omega t)`` 约定：

        Hx_inc =  sin(theta) * Ez_inc
        Hy_inc = -cos(theta) * Ez_inc

    在背景空气中 ``epsilon_air = 1``、``mu = 1``。返回值为与导出 monitor 网格
    对齐的实数 float32 数组。
    """
    ez_real, ez_imag = incident_ez_prior(row)
    ez = ez_real.astype(np.complex64) + 1j * ez_imag.astype(np.complex64)
    theta = math.radians(row.incident_angle_deg)
    hx = math.sin(theta) * ez
    hy = -math.cos(theta) * ez
    return {
        "incident_ez_real": np.ascontiguousarray(ez.real, dtype=np.float32),
        "incident_ez_imag": np.ascontiguousarray(ez.imag, dtype=np.float32),
        "incident_hx_real": np.ascontiguousarray(hx.real, dtype=np.float32),
        "incident_hx_imag": np.ascontiguousarray(hx.imag, dtype=np.float32),
        "incident_hy_real": np.ascontiguousarray(hy.real, dtype=np.float32),
        "incident_hy_imag": np.ascontiguousarray(hy.imag, dtype=np.float32),
    }


def _broadcast_constant(value: float, shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def build_input_channels(row: DatasetRow, *, channels: Iterable[str]) -> np.ndarray:
    """把请求的通道堆叠成 ``[C, Ny, Nx]`` float32 张量。"""
    channel_list = list(channels)
    unsupported = set(channel_list) - SUPPORTED_INPUT_CHANNELS
    if unsupported:
        raise ValueError(f"unsupported input channel(s): {sorted(unsupported)}")

    shape = row.epsilon.shape  # (Ny, Nx)
    prior_maps: dict[str, np.ndarray] | None = None
    layers: list[np.ndarray] = []
    for name in channel_list:
        if name == "epsilon":
            layers.append(row.epsilon.astype(np.float32, copy=True))
        elif name == "wavelength":
            layers.append(_broadcast_constant(row.wavelength_um, shape))
        elif name == "sin_incident_angle":
            layers.append(_broadcast_constant(math.sin(math.radians(row.incident_angle_deg)), shape))
        elif name == "cos_incident_angle":
            layers.append(_broadcast_constant(math.cos(math.radians(row.incident_angle_deg)), shape))
        elif name.startswith("incident_"):
            if prior_maps is None:
                prior_maps = incident_field_prior(row)
            layers.append(prior_maps[name])
        else:  # pragma: no cover - guarded above
            raise ValueError(f"unsupported input channel: {name!r}")

    return np.stack(layers, axis=0).astype(np.float32)


def incident_field_prior_fields(row: DatasetRow) -> np.ndarray:
    """6 通道入射场先验，按 FIELD_COMPONENT_ORDER 堆叠为 ``[6, Ny, Nx]``。

    与导出 ``fields`` 同通道顺序（hx_real, hx_imag, hy_real, hy_imag, ez_real,
    ez_imag），以便直接与总场做散射场拆分（ADR-0015）。返回 float32、与 monitor
    网格对齐。单位振幅、源平面相位为 0 的解析先验；FDTD 实际入射波幅度/相位与之
    不一致，须在训练侧按 beta 标定后再相减（见 ``maxwell_train.target``）。
    """
    priors = incident_field_prior(row)
    return np.stack(
        [
            priors["incident_hx_real"],
            priors["incident_hx_imag"],
            priors["incident_hy_real"],
            priors["incident_hy_imag"],
            priors["incident_ez_real"],
            priors["incident_ez_imag"],
        ],
        axis=0,
    ).astype(np.float32)
