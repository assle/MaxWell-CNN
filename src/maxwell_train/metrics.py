"""替代模型流程的评估指标。

报告监督场误差、Maxwell curl residual 以及面向论文的 relative field error，使得监督基线（``lambda_physics = 0``）也能对照物理残差评估。split 级汇总（mean、median、p90、max）由内存中的 per-case 值派生，不写 per-case 文件（ADR-0006）。所有指标在 FDTD 原始尺度场上计算；调用方须先对预测去标准化。

本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from maxwell_train.fields import FIELD_COMPONENT_ORDER, NUM_FIELD_CHANNELS
from maxwell_train.physics import masked_maxwell_curl_residual, maxwell_curl_residual

# 相对误差分母的数值下限，避免零目标时出现 0/0。
_RELATIVE_ERROR_EPS = 1e-12


def supervised_field_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """6 个场通道上的均方根误差（raw scale）。

    以 RMSE 报告，使其与场量纲一致，便于与 physics residual 比较。
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {prediction.shape} and target {target.shape} must match"
        )
    mse = torch.mean((prediction - target) ** 2).detach()
    return float(torch.sqrt(mse))


def relative_field_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = _RELATIVE_ERROR_EPS,
) -> float:
    """全部六个导出通道上的全场 L2 相对误差（raw scale）。

    ``relative_field_error = ||pred - target||_2 / (||target||_2 + eps)``

    在单条 simulation case 的六个场通道及整个空间场上计算（``[6, Ny, Nx]``）。批量 ``[N, 6, Ny, Nx]`` 张量被视为一个 case 计算单一全局比值；需 per-case 值时用 :func:`relative_field_error_per_case`。

    返回 JSON 干净的 Python float。
    """
    prediction, target = _as_2d_case_tensors(prediction, target)
    diff_norm = torch.linalg.vector_norm((prediction - target).flatten()).detach()
    target_norm = torch.linalg.vector_norm(target.flatten()).detach()
    return float(diff_norm / (target_norm + eps))


def relative_field_error_per_case(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    eps: float = _RELATIVE_ERROR_EPS,
) -> np.ndarray:
    """批量 ``[N, 6, Ny, Nx]`` split 的 per-case relative field error。

    返回 ``[N]`` NumPy 数组，元素为 JSON 干净的 Python float，每条 simulation case 一个。per-case 行仅在内存中保留到算完 split 汇总为止（ADR-0006），随后丢弃。
    """
    predictions, targets = _as_batched_case_tensors(predictions, targets)
    n_cases = predictions.shape[0]
    values = np.empty(n_cases, dtype=np.float64)
    flat_pred = predictions.reshape(n_cases, -1)
    flat_target = targets.reshape(n_cases, -1)
    diff_norm = torch.linalg.vector_norm(flat_pred - flat_target, dim=1).detach()
    target_norm = torch.linalg.vector_norm(flat_target, dim=1).detach()
    for i in range(n_cases):
        values[i] = float(diff_norm[i] / (target_norm[i] + eps))
    return values


def per_channel_relative_field_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = _RELATIVE_ERROR_EPS,
    channels: Sequence[str] = FIELD_COMPONENT_ORDER,
) -> dict[str, float]:
    """单条 case（``[6, Ny, Nx]``）的 per-channel relative field error。

    对每个通道 ``c``：``||pred_c - target_c||_2 / (||target_c||_2 + eps)``，在该通道整个空间场上计算。通道键遵循稳定的 HDF5 场通道顺序：``hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag``。
    """
    prediction, target = _as_2d_case_tensors(prediction, target)
    if prediction.shape[0] != len(channels):
        raise ValueError(
            f"prediction has {prediction.shape[0]} channels but {len(channels)} "
            f"channel names were given"
        )
    diff_norm = torch.linalg.vector_norm((prediction - target).reshape(len(channels), -1), dim=1).detach()
    target_norm = torch.linalg.vector_norm(target.reshape(len(channels), -1), dim=1).detach()
    return {
        name: float(diff_norm[i] / (target_norm[i] + eps))
        for i, name in enumerate(channels)
    }


def per_channel_relative_field_error_per_case(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    eps: float = _RELATIVE_ERROR_EPS,
    channels: Sequence[str] = FIELD_COMPONENT_ORDER,
) -> np.ndarray:
    """批量 split 的 per-case、per-channel relative field error。

    返回 ``[N, C]`` NumPy 数组，元素为 JSON 干净 float，``C`` 为通道数。用于构造 per-channel split 汇总。
    """
    predictions, targets = _as_batched_case_tensors(predictions, targets)
    n_cases = predictions.shape[0]
    n_channels = predictions.shape[1]
    if n_channels != len(channels):
        raise ValueError(
            f"predictions have {n_channels} channels but {len(channels)} "
            f"channel names were given"
        )
    flat_pred = predictions.reshape(n_cases, n_channels, -1)
    flat_target = targets.reshape(n_cases, n_channels, -1)
    diff_norm = torch.linalg.vector_norm(flat_pred - flat_target, dim=2).detach()
    target_norm = torch.linalg.vector_norm(flat_target, dim=2).detach()
    ratio = (diff_norm / (target_norm + eps)).cpu().numpy().astype(np.float64, copy=False)
    return ratio


def split_summary(per_case_values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """对 per-case 指标值做汇总：mean、median、p90、max。

    per-case 行不持久化（ADR-0006），仅存活到算完这些 split 级汇总为止。返回 JSON 安全 float。空输入返回全 ``None`` 汇总，使调用方在空 split 上不会崩溃。
    """
    arr = np.asarray(list(per_case_values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "median": None, "p90": None, "max": None}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def per_channel_split_summary(
    per_case_per_channel: np.ndarray,
    *,
    channels: Sequence[str] = FIELD_COMPONENT_ORDER,
) -> dict[str, dict[str, float | None]]:
    """由 ``[N, C]`` per-case 数组构造 per-channel split 汇总。

    返回 ``{channel: split_summary(...)}``，每通道含 ``mean/median/p90/max``。空 split 返回 per-channel ``None`` 汇总。
    """
    arr = np.asarray(per_case_per_channel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"per_case_per_channel must be 2D [N, C]; got shape {arr.shape}"
        )
    if arr.shape[1] != len(channels):
        raise ValueError(
            f"array has {arr.shape[1]} channels but {len(channels)} names were given"
        )
    if arr.shape[0] == 0:
        return {name: split_summary([]) for name in channels}
    return {name: split_summary(arr[:, i]) for i, name in enumerate(channels)}


def mean_physics_residual(
    prediction: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> float:
    """一批 raw-scale 预测上的 Maxwell curl residual 幅度均值。

    即便训练时 ``lambda_physics = 0`` 也可计算。
    """
    residual = maxwell_curl_residual(
        prediction,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    return float(residual.detach().mean())


def evaluate_split(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    clean_interior_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """为一个 split 计算 split 级指标。

    返回既有的 ``supervised_field_error`` 与 ``physics_residual``，加上面向论文的 ``relative_field_error`` 汇总（``{mean, median, p90, max}``）以及 per-channel relative field error 汇总。相对误差按 case 在内存中计算、汇总后丢弃 per-case 行（ADR-0006）。
    """
    full_domain_residual = mean_physics_residual(
        predictions,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    metrics: dict[str, Any] = {
        "supervised_field_error": supervised_field_error(predictions, targets),
        "physics_residual": full_domain_residual,
        "full_domain_physics_residual": full_domain_residual,
    }
    if clean_interior_mask is not None:
        metrics["masked_pred_residual"] = mean_masked_physics_residual(
            predictions,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
            mask=clean_interior_mask,
        )
        metrics["masked_target_residual"] = mean_masked_physics_residual(
            targets,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
            mask=clean_interior_mask,
        )

    rel_per_case = relative_field_error_per_case(predictions, targets)
    rel_summary = split_summary(rel_per_case)
    metrics["relative_field_error"] = rel_summary["median"]
    metrics["relative_field_error_mean"] = rel_summary["mean"]
    metrics["relative_field_error_median"] = rel_summary["median"]
    metrics["relative_field_error_p90"] = rel_summary["p90"]
    metrics["relative_field_error_max"] = rel_summary["max"]

    per_channel_per_case = per_channel_relative_field_error_per_case(predictions, targets)
    metrics["per_channel_relative_field_error"] = per_channel_split_summary(per_channel_per_case)

    return _json_clean(metrics)


def mean_masked_physics_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    mask: torch.Tensor,
) -> float:
    """一批 raw-scale 场上的 clean-interior Maxwell curl residual 均值。"""
    residual = masked_maxwell_curl_residual(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
        mask=mask,
    )
    return float(residual.detach().mean())


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, (float, int)) and not isinstance(obj, bool):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    return obj


def _as_2d_case_tensors(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """把单 case 场张量归一为 ``[6, Ny, Nx]`` 并做形状校验。"""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {prediction.shape} and target {target.shape} must match"
        )
    if prediction.dim() == 4:
        # 单 case [1, 6, Ny, Nx] 压缩为 [6, Ny, Nx]。
        if prediction.shape[0] != 1:
            raise ValueError(
                "relative_field_error expects a single case; got batch size "
                f"{prediction.shape[0]}. Use relative_field_error_per_case instead."
            )
        prediction = prediction.squeeze(0)
        target = target.squeeze(0)
    if prediction.dim() != 3:
        raise ValueError(
            f"relative_field_error expects [6, Ny, Nx]; got {prediction.shape}"
        )
    if prediction.shape[0] != NUM_FIELD_CHANNELS:
        raise ValueError(
            f"relative_field_error expects {NUM_FIELD_CHANNELS} field channels; got {prediction.shape[0]}"
        )
    return prediction.detach(), target.detach()


def _as_batched_case_tensors(
    predictions: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """把场张量归一为 ``[N, 6, Ny, Nx]`` 并做形状校验。"""
    if predictions.shape != targets.shape:
        raise ValueError(
            f"predictions {predictions.shape} and targets {targets.shape} must match"
        )
    if predictions.dim() == 3:
        predictions = predictions.unsqueeze(0)
        targets = targets.unsqueeze(0)
    if predictions.dim() != 4:
        raise ValueError(
            f"relative field error expects [N, 6, Ny, Nx]; got {predictions.shape}"
        )
    if predictions.shape[1] != NUM_FIELD_CHANNELS:
        raise ValueError(
            f"relative field error expects {NUM_FIELD_CHANNELS} field channels; got {predictions.shape[1]}"
        )
    return predictions.detach(), targets.detach()
