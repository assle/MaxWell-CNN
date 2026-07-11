"""替代模型流程的监督损失与物理信息损失。

第一版组合损失（计划 Task 7）：

    L = lambda_data * L_data + lambda_physics * L_maxwell_curl

``L_data`` 是 6 个导出场通道上的均方误差。``L_maxwell_curl`` 从配置的物理损失
族中选取：full-domain curl 或 clean-interior masked curl。当
``lambda_physics == 0`` 或 ``physics_loss == "none"`` 时，物理项整体跳过（不调用
Meep、不计算昂贵的残差），损失退化为纯监督 MSE。

预测应为 **FDTD 原始尺度**：若模型输出标准化场，调用方须先
``inverse_transform`` 再计算物理项（监督项在任一空间均可，只要预测与目标一致）。
本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

import torch

from maxwell_train.config import SUPPORTED_PHYSICS_LOSSES
from maxwell_train.physics import (
    masked_ez_wave_residual,
    masked_maxwell_curl_residual,
    ez_wave_residual,
    maxwell_curl_residual,
)


def supervised_field_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """6 个场通道上的均方误差。

    两个张量形状均为 ``[B, 6, Ny, Nx]``。返回标量。
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {prediction.shape} and target {target.shape} must match"
        )
    return torch.mean((prediction - target) ** 2)


def combined_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    lambda_data: float,
    lambda_physics: float,
    physics_loss: str = "full_domain_curl",
    clean_interior_mask: torch.Tensor | None = None,
    physics_prediction: torch.Tensor | None = None,
) -> torch.Tensor:
    """``lambda_data * L_data + lambda_physics * L_physics``。

    当 ``lambda_physics == 0`` 时不计算 curl residual，损失恰好是乘以
    ``lambda_data`` 的监督 MSE，无物理开销。``physics_loss`` 取 ``none``、
    ``full_domain_curl`` 或 ``masked_curl``。``epsilon``、``wavelength_um``、
    ``resolution`` 仅物理项需要，但放入签名以保证调用方始终传递完整上下文。

    监督项直接用给定的 ``prediction`` 与 ``target``。物理项在提供
    ``physics_prediction`` 时用它，否则用 ``prediction``；该张量须为 FDTD 原始
    尺度，物理项才有物理意义。
    """
    total, _data, _physics = loss_components(
        prediction,
        target,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
        lambda_data=lambda_data,
        lambda_physics=lambda_physics,
        physics_loss=physics_loss,
        clean_interior_mask=clean_interior_mask,
        physics_prediction=physics_prediction,
    )
    return total


def loss_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    lambda_data: float,
    lambda_physics: float,
    physics_loss: str = "full_domain_curl",
    clean_interior_mask: torch.Tensor | None = None,
    physics_prediction: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 ``(total_loss, data_loss, physics_loss)`` 三个独立标量。

    ``data_loss`` 是预测/目标空间（训练时为标准化空间，与现有监督基线行为一致）
    的监督 MSE，按 batch 平均。返回的 ``physics_loss`` 是所选 Maxwell curl
    residual 在 FDTD 原始尺度下的均值；当 ``lambda_physics == 0`` 或
    ``physics_loss == "none"`` 时为 ``0.0``（detached 标量），从而整体跳过物理
    路径。``total_loss = lambda_data * data_loss + lambda_physics * physics_loss``。

    训练与 validation 使用同一公式。validation 调用方须在 ``torch.no_grad()``
    下运行，确保无反向传播。
    """
    if physics_loss not in SUPPORTED_PHYSICS_LOSSES:
        raise ValueError(
            f"unsupported physics_loss {physics_loss!r}; "
            f"supported: {sorted(SUPPORTED_PHYSICS_LOSSES)}"
        )
    data_term = supervised_field_loss(prediction, target)
    if lambda_physics == 0.0 or physics_loss == "none":
        zero = torch.zeros((), dtype=data_term.dtype, device=data_term.device)
        total = lambda_data * data_term
        return total, data_term.detach(), zero

    physics_fields = physics_prediction if physics_prediction is not None else prediction
    if physics_loss == "full_domain_curl":
        physics_term = maxwell_curl_residual(
            physics_fields,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
        )
    elif physics_loss == "masked_curl":
        if clean_interior_mask is None:
            raise ValueError("clean_interior_mask is required for masked_curl loss")
        physics_term = masked_maxwell_curl_residual(
            physics_fields,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
            mask=clean_interior_mask,
        )
    elif physics_loss == "ez_wave":
        physics_term = ez_wave_residual(
            physics_fields,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
        )
    else:  # masked_ez_wave
        if clean_interior_mask is None:
            raise ValueError("clean_interior_mask is required for masked_ez_wave loss")
        physics_term = masked_ez_wave_residual(
            physics_fields,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
            mask=clean_interior_mask,
        )
    # maxwell_curl_residual 返回按 batch 的 [B] 张量；取均值为标量，以便与标量监督项组合。
    physics_term = physics_term.mean()
    total = lambda_data * data_term + lambda_physics * physics_term
    return total, data_term.detach(), physics_term.detach()
