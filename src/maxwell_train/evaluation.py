"""评估接口：把物理上下文收敛到一处，暴露 train/validation/test 的评估入口。

原先散落在 ``train.py`` 里的评估路径（去标准化、损失分项、split 级指标、
checkpoint test 评估、clean-interior 掩膜构造）在此收敛为一个深模块。物理
上下文（``wavelength_um``、``resolution``、``lambda_*``、``physics_loss``、
``standardizer``、``device``）只在构造时注入一次，评估方法不再逐层透传这些
参数（架构优化 #1，Shape A：train.py 退化为编排层）。

损失分项统一经 :meth:`Evaluator.compute_loss` 调用
:func:`maxwell_train.losses.loss_components`，使 lambda / 波长 / 分辨率等上下文
只有一处定义，而非在多个签名里重复。本模块位于训练侧模块边界之后
（ADR-0005），不得 import Meep 后端。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import math

import torch
from torch.utils.data import DataLoader

from maxwell_train.checkpoint import load_model_from_checkpoint
from maxwell_train.config import TrainConfig
from maxwell_train.losses import loss_components
from maxwell_train.metrics import evaluate_split
from maxwell_train.physics import build_clean_interior_mask, reconstruct_total_from_ez
from maxwell_train.standardization import FieldChannelStandardizer


class Evaluator:
    """持有物理上下文一次的评估器（train/validation/test 评估的单一入口）。

    构造时注入 ``config``、``standardizer``、``device``、``wavelength_um``、
    ``resolution``；此后 ``collect_predictions`` / ``split_row`` /
    ``test_checkpoint`` 等方法直接复用这些上下文，调用方无需再透传。
    """

    def __init__(
        self,
        *,
        config: TrainConfig,
        standardizer: FieldChannelStandardizer,
        device: torch.device,
        wavelength_um: float,
        resolution: int,
    ) -> None:
        self._config = config
        self._standardizer = standardizer
        self._device = device
        self._wavelength_um = wavelength_um
        self._resolution = resolution

    @property
    def physics_enabled(self) -> bool:
        """是否启用物理损失项（``lambda_physics`` 非零且 ``physics_loss`` 非 none）。"""
        return (
            self._config.loss.lambda_physics != 0.0
            and self._config.loss.physics_loss != "none"
        )

    def destandardize(self, fields: torch.Tensor) -> torch.Tensor:
        """可微地把 torch 张量逆变换回 FDTD 原始尺度。

        直接在 torch 中使用 standardizer 的 mean/std，以保留 autograd 图（NumPy
        :meth:`inverse_transform` 会 detach）。变换为仿射：每通道
        ``raw = std * standardized + mean``，按任意前导 batch 形状广播，通道轴在
        -3 位置。
        """
        mean = torch.as_tensor(self._standardizer.mean, dtype=fields.dtype, device=fields.device)
        std = torch.as_tensor(self._standardizer.std, dtype=fields.dtype, device=fields.device)
        # std 下限与 FieldChannelStandardizer._STD_FLOOR 一致。
        std = std + 1e-12
        num_channels = int(self._standardizer.num_channels)
        shape = [1] * fields.dim()
        shape[-3] = num_channels
        mean = mean.reshape(shape)
        std = std.reshape(shape)
        return fields * std + mean

    def reconstruct_total(self, fields_std: torch.Tensor, incident: torch.Tensor) -> torch.Tensor:
        """把模型/目标（标准化空间）还原为 FDTD 原始尺度的总场。

        ``prediction_target == "total"``（默认，监督基线）时输出即总场，仅去标准化。
        ``prediction_target == "scattered"``（ADR-0015）时网络预测 6 通道散射场，须加上
        标定入射场 ``incident``（raw 尺度 ``[B, 6, Ny, Nx]``）重构总场。
        ``prediction_target == "scattered_ez"``（issue #31）时网络预测 2 通道散射场 Ez，
        由离散 Faraday 推导 H、与标定入射场 Ez 重构总场 6 通道；评估指标与物理残差都
        在此重构总场上算。变换可微，保留 autograd 图。
        """
        raw = self.destandardize(fields_std)
        target = self._config.prediction_target
        if target == "scattered":
            return raw + incident
        if target == "scattered_ez":
            omega = 2.0 * math.pi / self._wavelength_um
            incident_ez = incident[:, 4:6]  # [B, 2, Ny, Nx] 标定入射场 Ez
            return reconstruct_total_from_ez(
                raw, incident_ez, omega=omega, resolution=self._resolution
            )
        return raw

    def compute_loss(
        self,
        pred_std: torch.Tensor,
        target_std: torch.Tensor,
        *,
        epsilon: torch.Tensor,
        physics_prediction: torch.Tensor | None = None,
        clean_interior_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算 ``(total, data, physics)`` 损失分项，封装已存储的物理上下文。

        ``epsilon`` 形状为 ``[B, Ny, Nx]``（与 :func:`loss_components` 一致）。
        ``lambda_data`` / ``lambda_physics`` / ``physics_loss`` / ``wavelength_um``
        / ``resolution`` 取自构造时注入的 config 与上下文，调用方无需再传。
        """
        return loss_components(
            pred_std,
            target_std,
            epsilon=epsilon,
            wavelength_um=self._wavelength_um,
            resolution=self._resolution,
            lambda_data=self._config.loss.lambda_data,
            lambda_physics=self._config.loss.lambda_physics,
            physics_loss=self._config.loss.physics_loss,
            clean_interior_mask=clean_interior_mask,
            physics_prediction=physics_prediction,
        )

    def build_mask(
        self,
        epsilon: torch.Tensor,
        source_x_um: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """按配置构造 clean-interior 掩膜；未启用时返回 ``None``。

        metrics 侧 ``enabled`` 优先；否则当 ``physics_loss == "masked_curl"`` 时
        为 loss 侧构造掩膜。``epsilon`` 形状为 ``[B, 1, Ny, Nx]``，内部取
        ``[:, 0]`` 还原为 ``[B, Ny, Nx]``。
        """
        metrics_mask = self._config.metrics.masked_physics_residual
        loss_mask = self._config.loss.masked_physics_residual
        if metrics_mask.enabled:
            mask_config = metrics_mask
        elif self._config.loss.physics_loss in ("masked_curl", "masked_ez_wave"):
            mask_config = loss_mask
        else:
            return None
        if source_x_um is None:
            raise ValueError("masked residual metrics require source_position_x_um")
        return build_clean_interior_mask(
            epsilon[:, 0],
            resolution=self._resolution,
            source_position_x_um=source_x_um,
            edge_exclusion_um=mask_config.edge_exclusion_um,
            source_exclusion_um=mask_config.source_exclusion_um,
            interface_exclusion_um=mask_config.interface_exclusion_um,
        )

    def collect_predictions(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        *,
        compute_loss: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, float]]:
        """无梯度更新地把一个 split 跑过模型。

        返回去标准化的 raw-scale ``(predictions, targets, epsilon[N,Ny,Nx])``，外加
        可选 clean-interior 掩膜与 split 的平均损失分项 dict
        （``total_loss`` / ``data_loss`` / ``physics_loss``）。``compute_loss`` 为
        False 时损失 dict 为空。
        """
        model.eval()
        preds, targets_raw, epsilons, masks = [], [], [], []
        loss_counts = 0
        total_loss_sum = 0.0
        data_loss_sum = 0.0
        physics_loss_sum = 0.0
        with torch.no_grad():
            for batch in loader:
                inputs, fields_std, epsilon = batch[:3]
                inputs = inputs.to(self._device)
                fields_std = fields_std.to(self._device)
                epsilon_dev = epsilon.to(self._device)
                incident_dev = batch[3].to(self._device)
                pred_std = model(inputs)
                pred_raw = self.reconstruct_total(pred_std, incident_dev)
                target_raw = self.reconstruct_total(fields_std, incident_dev)
                preds.append(pred_raw.cpu())
                targets_raw.append(target_raw.cpu())
                epsilons.append(epsilon.cpu())
                clean_mask_dev = None
                if len(batch) > 4:
                    clean_mask_dev = batch[4].to(self._device)
                    masks.append(batch[4].cpu())
                if compute_loss:
                    total, data, physics = self.compute_loss(
                        pred_std,
                        fields_std,
                        epsilon=epsilon_dev[:, 0],
                        physics_prediction=pred_raw,
                        clean_interior_mask=clean_mask_dev,
                    )
                    total_loss_sum += float(total.detach())
                    data_loss_sum += float(data.detach())
                    physics_loss_sum += float(physics.detach())
                    loss_counts += 1
        predictions = torch.cat(preds, dim=0)
        targets_all = torch.cat(targets_raw, dim=0)
        epsilon_all = torch.cat(epsilons, dim=0)[:, 0]  # [N, Ny, Nx]
        mask_all = torch.cat(masks, dim=0) if masks else None
        loss_metrics: dict[str, float] = {}
        if compute_loss and loss_counts > 0:
            loss_metrics = {
                "total_loss": total_loss_sum / loss_counts,
                "data_loss": data_loss_sum / loss_counts,
                "physics_loss": physics_loss_sum / loss_counts,
            }
        return predictions, targets_all, epsilon_all, mask_all, loss_metrics

    def split_row(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        *,
        epoch: int,
        split: str,
    ) -> dict[str, Any]:
        """评估一个 split 并构造用于 ``metrics.jsonl``/csv 的指标行。

        计算损失分项（无反向传播）与 split 级场指标，基于去标准化的 raw-scale
        预测与目标。
        """
        predictions, targets, epsilon, clean_mask, loss_metrics = self.collect_predictions(
            model, loader, compute_loss=True
        )
        field_metrics = evaluate_split(
            predictions,
            targets,
            epsilon=epsilon,
            wavelength_um=self._wavelength_um,
            resolution=self._resolution,
            clean_interior_mask=clean_mask,
        )
        return {
            "epoch": epoch,
            "split": split,
            **loss_metrics,
            **field_metrics,
        }

    def test_checkpoint(
        self,
        path: Path,
        test_loader: DataLoader | None,
    ) -> dict[str, Any] | None:
        """对一个已保存 checkpoint 评估 test split。

        无 test split 时返回 ``None``。从磁盘加载 checkpoint（反映已保存状态），
        计算损失分项（无反向传播）与 split 级场指标，基于去标准化的 raw-scale
        预测与目标。
        """
        if test_loader is None:
            return None
        model = load_model_from_checkpoint(path, device=self._device)
        predictions, targets, epsilon, clean_mask, loss_metrics = self.collect_predictions(
            model, test_loader, compute_loss=True
        )
        field_metrics = evaluate_split(
            predictions,
            targets,
            epsilon=epsilon,
            wavelength_um=self._wavelength_um,
            resolution=self._resolution,
            clean_interior_mask=clean_mask,
        )
        return {
            **loss_metrics,
            **field_metrics,
        }
