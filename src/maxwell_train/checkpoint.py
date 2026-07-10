"""训练检查点的保存 / 加载 / 重建（payload schema 的唯一 owner）。

把原先散落在 train.py 里的检查点 I/O 收敛到一个深模块：payload 的键名与结构
只在此处定义，save 与 load 共用同一份 schema，避免两侧各写一遍。state dict
存于 CPU，使 checkpoint 可在任意设备加载。

本模块位于训练侧模块边界之后（ADR-0005），不得 import Meep 后端。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from maxwell_train.config import TrainConfig
from maxwell_train.models.unet import UNet
from maxwell_train.standardization import FieldChannelStandardizer


def to_cpu_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """把 state dict 中每个张量移到 CPU，使 checkpoint 设备无关。"""
    return {key: tensor.detach().cpu() for key, tensor in state_dict.items()}


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    config: TrainConfig,
    standardizer: FieldChannelStandardizer,
    device: torch.device,
    epoch: int,
    selection_metric: float | None,
) -> None:
    """保存足以重新加载并评估的 checkpoint payload。

    ``selection_metric`` 是用于挑选 ``best_validation.pt`` 的 validation
    ``relative_field_error_median``（``final.pt`` 为 ``None``）。state dict 存于
    CPU，使 checkpoint 可在任意设备加载。
    """
    payload = {
        "model_state_dict": to_cpu_state_dict(model.state_dict()),
        "model_config": {
            "in_channels": config.model.in_channels,
            "out_channels": config.model.out_channels,
            "base_channels": config.model.base_channels,
            "depth": config.model.depth,
        },
        "standardizer": standardizer.to_dict(),
        "lambda_data": config.loss.lambda_data,
        "lambda_physics": config.loss.lambda_physics,
        "device": str(device),
        "epoch": epoch,
        "selection_metric": selection_metric,
    }
    torch.save(payload, path)


def load_model_from_checkpoint(
    path: Path,
    *,
    device: torch.device,
) -> torch.nn.Module:
    """从已保存 checkpoint 重建并加载 U-Net。

    模型结构读自 checkpoint 自带的 ``model_config``（不依赖外部 config），保证
    加载到的结构与保存时完全一致。
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = UNet(
        in_channels=checkpoint["model_config"]["in_channels"],
        out_channels=checkpoint["model_config"]["out_channels"],
        base_channels=checkpoint["model_config"]["base_channels"],
        depth=checkpoint["model_config"]["depth"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_standardizer_from_checkpoint(path: Path) -> FieldChannelStandardizer:
    """从已保存 checkpoint 重建场通道 standardizer。

    用于离线诊断脚本（issue #28 p90 尾部诊断）：加载 best_validation.pt 的
    standardizer 而无需在 train split 上重新拟合，保证与训练时完全一致。
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return FieldChannelStandardizer.from_dict(checkpoint["standardizer"])
