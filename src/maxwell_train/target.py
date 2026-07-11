"""散射场预测目标的构造与重构（ADR-0015）。

网络预测散射场（导出总场减去入射场先验），监督损失与通道标准化在散射场上算，
评估与物理残差在重构总场（散射 + 入射）上算。HDF5 仍导出总场；散射场拆分是训练侧
决策，不 import Meep 后端（ADR-0005）。

关键更正（稳态收敛检查发现）：FDTD 线源驱动的入射波与解析单位先验不一致——

* 源振幅与场振幅无线性 1:1 关系（Meep 电流源约定），实测入射幅度 |beta| 约 0.2–0.5；
* 复值场（k_point 启用）随提取时间做 ``exp(-i omega t)`` 全局相位旋转，导出相位随
  ``simulation_time`` 改变且随波长不同。

故 PRD 字面的 ``total - prior``（beta=1）会留下比散射还大的入射残余（实测散射场达
总场 2.7 倍），反而有害。本模块把入射先验按复标量 beta 标定到该 case 的 FDTD 实际
尺度再相减（user story 4：先验与 FDTD 实际入射波一致）：``scattered = total -
beta * prior``，beta 由全场三分量最小二乘 ``total ≈ beta * prior`` 拟合。标定后散射
场降到总场约 0.84 倍；残余含真实背散射与有限线源非平面波结构，散射场目标的净收益
由 A/B 实验验证。
"""
from __future__ import annotations

import numpy as np

from maxwell_train.dataset import DatasetRow
from maxwell_train.input_channels import incident_field_prior_fields


def _to_complex_components(fields: np.ndarray) -> np.ndarray:
    """``[6, Ny, Nx]`` 实通道 -> ``[3, Ny, Nx]`` 复数 (hx, hy, ez)。"""
    fields = np.asarray(fields, dtype=np.float32)
    hx = fields[0].astype(np.complex64) + 1j * fields[1].astype(np.complex64)
    hy = fields[2].astype(np.complex64) + 1j * fields[3].astype(np.complex64)
    ez = fields[4].astype(np.complex64) + 1j * fields[5].astype(np.complex64)
    return np.stack([hx, hy, ez], axis=0)


def _from_complex_components(comp: np.ndarray) -> np.ndarray:
    """``[3, Ny, Nx]`` 复数 -> ``[6, Ny, Nx]`` 实 float32（场通道顺序）。"""
    return np.stack(
        [comp[0].real, comp[0].imag, comp[1].real, comp[1].imag, comp[2].real, comp[2].imag],
        axis=0,
    ).astype(np.float32)


def fit_incident_calibration(prior_fields: np.ndarray, total_fields: np.ndarray) -> complex:
    """拟合复标量 beta 使 ``total ≈ beta * prior``（全场三分量联合最小二乘）。

    ``beta = <prior, total> / <prior, prior>``，``<a,b> = sum(conj(a) b)`` 在 hx/hy/ez
    三分量与全部网格点上求和。入射波是单一平面波，三分量共享同一复 beta。
    """
    prior_c = _to_complex_components(prior_fields)
    total_c = _to_complex_components(total_fields)
    denominator = np.vdot(prior_c, prior_c)  # sum |prior|^2，实数 > 0
    if denominator == 0:
        return 0j
    return complex(np.vdot(prior_c, total_c) / denominator)


def calibrated_incident_fields(prior_fields: np.ndarray, beta: complex) -> np.ndarray:
    """``beta * prior``，返回 ``[6, Ny, Nx]`` 实数（标定到 FDTD 尺度的入射场）。"""
    calibrated = beta * _to_complex_components(prior_fields)
    return _from_complex_components(calibrated)


def scattered_fields(total_fields: np.ndarray, calibrated_incident: np.ndarray) -> np.ndarray:
    """散射场 = 总场 − 标定入射场（``[6, Ny, Nx]`` 实数，逐通道相减）。"""
    return (
        np.asarray(total_fields, dtype=np.float32)
        - np.asarray(calibrated_incident, dtype=np.float32)
    )


def reconstruct_total_fields(scattered: np.ndarray, calibrated_incident: np.ndarray) -> np.ndarray:
    """重构总场 = 散射场 + 标定入射场（与 :func:`scattered_fields` 互逆）。"""
    return (
        np.asarray(scattered, dtype=np.float32)
        + np.asarray(calibrated_incident, dtype=np.float32)
    )


def calibrated_incident_for_row(row: DatasetRow) -> np.ndarray:
    """单 case 的标定入射场：解析先验按 beta 标定到该 case FDTD 总场尺度。

    beta 从该 case 的导出总场与解析先验拟合（入射波是主导分量，故全场拟合稳定）。
    返回 ``[6, Ny, Nx]`` float32，用于构造散射目标与重构总场。
    """
    prior = incident_field_prior_fields(row)
    beta = fit_incident_calibration(prior, row.fields)
    return calibrated_incident_fields(prior, beta)


# 散射场 Ez（2 通道）目标：issue #31 Ez 预测 + Faraday 推导结构改造。
# 网络只预测散射场 Ez（ez_real, ez_imag），由离散 Faraday 推导 Hx/Hy。
_EZ_REAL, _EZ_IMAG = 4, 5


def scattered_ez_fields(total_fields: np.ndarray, calibrated_incident: np.ndarray) -> np.ndarray:
    """散射场 Ez（2 通道）= 总场 Ez − 标定入射场 Ez。

    ``total_fields`` / ``calibrated_incident`` 为 ``[6, Ny, Nx]``（或带 batch 前导）
    实场；取 Ez 通道（索引 4/5）逐通道相减，返回 ``[..., 2, Ny, Nx]`` float32。
    标定入射场沿用既有 :func:`calibrated_incident_for_row`（β 逐 case 三分量最小二乘，
    ADR-0015；Ez 模式只用其 Ez 通道，H 通道由 Faraday 推导、不使用先验 H）。
    """
    total = np.asarray(total_fields, dtype=np.float32)
    incident = np.asarray(calibrated_incident, dtype=np.float32)
    return total[..., _EZ_REAL:_EZ_IMAG + 1, :, :] - incident[..., _EZ_REAL:_EZ_IMAG + 1, :, :]


def calibrated_incident_ez_for_row(row: DatasetRow) -> np.ndarray:
    """单 case 的标定入射场 Ez（2 通道），用于 Ez 模式总场重构。

    返回 ``[2, Ny, Nx]`` float32（ez_real, ez_imag）= ``beta * incident_Ez_prior``。
    β 从该 case 三分量最小二乘拟合（与 6 通道模式同一 β，ADR-0015）。
    """
    cal = calibrated_incident_for_row(row)  # [6, Ny, Nx]
    return cal[_EZ_REAL:_EZ_IMAG + 1, :, :].copy()
