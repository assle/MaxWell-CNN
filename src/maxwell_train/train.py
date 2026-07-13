"""第一版替代模型流程的最小训练 CLI。

用法::

    python -m maxwell_train.train --config configs/train_unet_v1.yaml

加载训练配置，从 HDF5 数据集构造参数留出 train/validation/test 切分，在 train split 上拟合训练侧场通道标准化，训练 U-Net 替代模型，并在唯一 Training run 目录下记录按 epoch 的 train/validation 指标（ADR-0006）。

首次 run 默认是监督基线（``lambda_physics = 0``）；非零 ``lambda_physics`` 把 full-domain Maxwell curl residual 加入损失。每个 epoch 评估 train 与 validation split（无梯度更新），并向 ``metrics.jsonl`` 与 ``metrics.csv`` 各追加一行 train、一行 validation。best checkpoint 按最低 validation ``relative_field_error_median`` 选取，存为 ``best_validation.pt``；最终模型存为 ``final.pt``。训练后，test split **只** 对 ``best_validation.pt`` 与 ``final.pt`` 评估（test 绝不驱动模型选择，也绝不按 epoch 评估），结果写入 ``summary.json``。当 ``outputs.plot`` 为真时，从持久化的 ``metrics.jsonl`` 与 ``summary.json`` 一次性生成面向论文的图。

无分布式训练、超参搜索、实验跟踪、resume、masked residual。本模块为编排层：评估路径由 :class:`maxwell_train.evaluation.Evaluator` 承载，checkpoint I/O 由 :mod:`maxwell_train.checkpoint` 承载。本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

import argparse
import random
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from maxwell_train.checkpoint import save_checkpoint
from maxwell_train.config import TrainConfig, load_train_config
from maxwell_train.dataset import HDF5FieldDataset
from maxwell_train.dataset import DatasetRow
from maxwell_train.evaluation import Evaluator
from maxwell_train.experiment import TrainingRun
from maxwell_train.input_channels import build_input_channels
from maxwell_train.models.unet import UNet
from maxwell_train.standardization import FieldChannelStandardizer
from maxwell_train.splits import build_split
from maxwell_train.target import calibrated_incident_for_row, scattered_ez_fields, scattered_fields


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a U-Net surrogate on a fixed-shape FDTD dataset."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to training YAML.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override training.seed (model init/data-shuffle seed). split.seed is never changed, so the train/val/test case partition stays fixed across seeds.",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """为 python、NumPy、PyTorch 做确定性 seed 设置。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _select_training_device() -> torch.device:
    """当 PyTorch 能看到 NVIDIA GPU 时用 CUDA 训练。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _materialize_split(
    rows_by_case_id: dict[int, DatasetRow],
    case_ids: np.ndarray,
    channels: list[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """为一组 case 构造输入张量、原始总场目标、epsilon 与标定入射场。

    返回 ``(inputs, fields_raw, epsilon, source_x_um, incident, wavelength_um,
    resolution)``。``inputs`` 为 ``[N, C, Ny, Nx]``，``fields_raw``/``epsilon``/
    ``incident`` 为 ``[N, 6/1/6, Ny, Nx]``。``incident`` 是按 beta 标定到 FDTD 实际
    尺度的解析入射场先验（ADR-0015），用于散射场拆分与总场重构；训练侧不 import
    Meep（ADR-0005）。数据集定形，所有 case 共享同一网格。
    """
    rows = [rows_by_case_id[int(cid)] for cid in case_ids]
    inputs = np.stack([build_input_channels(r, channels=channels) for r in rows], axis=0)
    fields = np.stack([r.fields for r in rows], axis=0)
    epsilon = np.stack([r.epsilon for r in rows], axis=0)
    incident = np.stack([calibrated_incident_for_row(r) for r in rows], axis=0)
    source_x_um = np.asarray(
        [r.params["simulation_params"]["source_position_x_um"] for r in rows],
        dtype=np.float32,
    )
    wavelength_um = float(rows[0].wavelength_um)
    resolution = int(rows[0].params["simulation_params"]["resolution"])
    return (
        torch.from_numpy(inputs).float(),
        torch.from_numpy(fields).float(),
        torch.from_numpy(epsilon).float().unsqueeze(1),  # [N,1,Ny,Nx]
        torch.from_numpy(source_x_um).float(),
        torch.from_numpy(incident).float(),  # [N,6,Ny,Nx] 标定入射场
        wavelength_um,
        resolution,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_train_config(args.config)
    if args.seed is not None:
        # Only the model-init/data-shuffle seed is overridden; split.seed stays
        # fixed so the train/val/test case partition is identical across seeds
        # (issue #27: 3-seed consolidation measures model variance, not split variance).
        config = replace(
            config, training=replace(config.training, seed=args.seed)
        )
    run_training(config, source_path=args.config)


def run_training(config: TrainConfig, *, source_path: str | Path | None = None) -> None:
    set_seed(config.training.seed)
    device = _select_training_device()
    print(f"Using training device: {device}")

    run = TrainingRun.create(config, source_path=source_path)
    print(f"Training run directory: {run.run_dir}")
    try:
        _train(config, run, device=device)
        if config.outputs.plot:
            from maxwell_train.plots import generate_run_plots

            generate_run_plots(run.run_dir)
            print(f"Wrote plots: {run.run_dir / 'plots'}")
    except Exception:
        run.mark_failed()
        raise
    run.mark_completed()


def _train(config: TrainConfig, run: TrainingRun, *, device: torch.device) -> None:
    channels = list(config.inputs.channels)

    with HDF5FieldDataset(config.dataset.path) as dataset:
        case_ids = dataset.case_ids().astype(np.int64)
        angles = dataset.incident_angles().astype(np.float64)
        geometry_ids = dataset.geometry_ids()
        split = build_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            geometry_ids=geometry_ids,
            split=config.split,
        )

        # Bulk-read all cases once (efficient single HDF5 pass) and index by
        # case_id, instead of slow per-slab __getitem__ reads repeated per split.
        rows_by_case_id = {row.case_id: row for row in dataset.read_all_rows()}

        train_in, train_fields, train_eps, train_source_x, train_incident, wavelength_um, resolution = _materialize_split(
            rows_by_case_id, split.train, channels
        )
        if len(split.validation) > 0:
            val_in, val_fields, val_eps, val_source_x, val_incident, _, _ = _materialize_split(
                rows_by_case_id, split.validation, channels
            )
        else:
            val_in = val_fields = val_eps = val_source_x = val_incident = None
        if len(split.test) > 0:
            test_in, test_fields, test_eps, test_source_x, test_incident, _, _ = _materialize_split(
                rows_by_case_id, split.test, channels
            )
        else:
            test_in = test_fields = test_eps = test_source_x = test_incident = None

        # Bulk row data is no longer needed: np.stack in _materialize_split copies
        # into independent tensors, so the underlying views can be released.
        del rows_by_case_id

        # 仅在 train split 上拟合标准化（不泄漏 val/test）。散射场目标（ADR-0015）下，
        # 标准化在散射场（总场 − 标定入射场）上拟合，把优化压力集中到透镜扰动。
        prediction_target = config.prediction_target

        def _target_raw_np(fields_np: np.ndarray, incident_np: np.ndarray) -> np.ndarray:
            if prediction_target == "scattered":
                return scattered_fields(fields_np, incident_np)
            if prediction_target == "scattered_ez":
                return scattered_ez_fields(fields_np, incident_np)
            return np.asarray(fields_np, dtype=np.float32)

        from maxwell_train.fields import EZ_FIELD_COMPONENT_ORDER

        standardizer = FieldChannelStandardizer.fit(
            _target_raw_np(train_fields.numpy(), train_incident.numpy()),
            field_component_order=EZ_FIELD_COMPONENT_ORDER
            if prediction_target == "scattered_ez" else None,
        )

        # Evaluator 持有物理上下文一次，后续评估 / 掩膜构造复用同一实例（架构 #1，Shape A）。
        evaluator = Evaluator(
            config=config,
            standardizer=standardizer,
            device=device,
            wavelength_um=wavelength_um,
            resolution=resolution,
        )

        def _std_np(arr_np: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(standardizer.transform(arr_np)).float()

        train_inputs = train_in
        train_targets_std = _std_np(_target_raw_np(train_fields.numpy(), train_incident.numpy()))
        train_epsilon = train_eps
        train_mask = evaluator.build_mask(train_epsilon, train_source_x)
        # batch 布局：(inputs, targets_std, epsilon, incident[, mask])。
        # incident = 标定入射场（raw 尺度），scattered 目标下用于重构总场。
        train_tensors = [train_inputs, train_targets_std, train_epsilon, train_incident]
        if train_mask is not None:
            train_tensors.append(train_mask)
        train_ds = TensorDataset(*train_tensors)
        train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)

        def _make_loader(inputs, fields, epsilon, source_x, incident):
            if inputs is None:
                return None
            targets_std = _std_np(_target_raw_np(fields.numpy(), incident.numpy()))
            tensors = [inputs, targets_std, epsilon, incident]
            mask = evaluator.build_mask(epsilon, source_x)
            if mask is not None:
                tensors.append(mask)
            return DataLoader(TensorDataset(*tensors), batch_size=config.training.batch_size)

        val_loader = _make_loader(val_in, val_fields, val_eps, val_source_x, val_incident)
        test_loader = _make_loader(test_in, test_fields, test_eps, test_source_x, test_incident)

        model = UNet(
            in_channels=config.model.in_channels,
            out_channels=config.model.out_channels,
            base_channels=config.model.base_channels,
            depth=config.model.depth,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

        # 可选 cosine annealing LR schedule（issue #28）：默认 lr_schedule="none" = 恒定 lr
        # （向后兼容，A/B 复现不受影响）。配置 cosine 时构造 CosineAnnealingLR，
        # 每 epoch 末 step()，使末段步长收窄、外推稳定收敛。
        scheduler = None
        if config.training.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config.training.epochs,
                eta_min=config.training.lr_schedule_min_lr,
            )

        run.ensure_checkpoints_dir()
        best_metric: float | None = None
        best_epoch: int | None = None

        for epoch in range(1, config.training.epochs + 1):
            # 记录本 epoch 训练用的学习率（scheduler step 前的值），写入指标行以便追踪 lr 衰减曲线。
            current_lr = optimizer.param_groups[0]["lr"]

            _train_one_epoch(
                model,
                train_loader,
                optimizer=optimizer,
                evaluator=evaluator,
                device=device,
            )

            # 无梯度更新地评估 train 与 validation split；每个 split 追加一行。test 绝不按 epoch 评估。
            train_row = evaluator.split_row(model, train_loader, epoch=epoch, split="train")
            train_row["learning_rate"] = current_lr
            run.append_metric_row(train_row)

            if val_loader is not None:
                val_row = evaluator.split_row(
                    model, val_loader, epoch=epoch, split="validation"
                )
                val_row["learning_rate"] = current_lr
                run.append_metric_row(val_row)

                # 按最低 validation median relative field error 选 best checkpoint（绝不用 test 指标）。改进时保存。
                val_metric = val_row["relative_field_error_median"]
                if val_metric is not None and (best_metric is None or val_metric < best_metric):
                    best_metric = val_metric
                    best_epoch = epoch
                    save_checkpoint(
                        run.best_validation_checkpoint_path,
                        model=model,
                        config=config,
                        standardizer=standardizer,
                        device=device,
                        epoch=epoch,
                        selection_metric=val_metric,
                    )
            print(f"epoch {epoch}/{config.training.epochs}: wrote train/validation metrics")

            # epoch 末步进 scheduler（cosine decay）。无 schedule 时不步进（恒定 lr）。
            if scheduler is not None:
                scheduler.step()

        # 始终保存最终模型。不保存周期性 epoch_N checkpoint。
        final_epoch = config.training.epochs
        save_checkpoint(
            run.final_checkpoint_path,
            model=model,
            config=config,
            standardizer=standardizer,
            device=device,
            epoch=final_epoch,
            selection_metric=None,
        )
        print(f"Wrote metrics: {run.metrics_jsonl_path}")

        # test split 只对 best_validation.pt 与 final.pt 评估。best checkpoint 从磁盘加载，反映已保存状态。
        best_test_metrics = (
            evaluator.test_checkpoint(run.best_validation_checkpoint_path, test_loader)
            if run.best_validation_checkpoint_path.exists()
            else None
        )

        final_test_metrics = evaluator.test_checkpoint(run.final_checkpoint_path, test_loader)

        summary = {
            "epochs": config.training.epochs,
            "device": str(device),
            "lambda_data": config.loss.lambda_data,
            "lambda_physics": config.loss.lambda_physics,
            "lr_schedule": config.training.lr_schedule,
            "lr_schedule_min_lr": config.training.lr_schedule_min_lr,
            "final_learning_rate": optimizer.param_groups[0]["lr"],
            "train_cases": int(len(split.train)),
            "validation_cases": int(len(split.validation)),
            "test_cases": int(len(split.test)),
            "best_validation": {
                "epoch": best_epoch,
                "validation_relative_field_error_median": best_metric,
                "test": best_test_metrics,
            },
            "final": {
                "epoch": final_epoch,
                "test": final_test_metrics,
            },
        }
        run.write_summary(summary)
        print(f"Wrote summary: {run.summary_path}")


def _train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    evaluator: Evaluator,
    device: torch.device,
) -> None:
    """在 train split 上做一个梯度下降 epoch。"""
    model.train()
    for batch in train_loader:
        inputs, targets_std, epsilon = batch[:3]
        inputs = inputs.to(device)
        targets_std = targets_std.to(device)
        epsilon = epsilon.to(device)
        incident = batch[3].to(device)
        clean_mask = batch[4].to(device) if len(batch) > 4 else None
        optimizer.zero_grad()
        pred_std = model(inputs)

        physics_prediction = None
        if evaluator.physics_enabled:
            # 物理残差在重构总场（散射 + 标定入射）上算（ADR-0015）。
            physics_prediction = evaluator.reconstruct_total(pred_std, incident)
        loss, _data, _physics = evaluator.compute_loss(
            pred_std,
            targets_std,
            epsilon=epsilon[:, 0],
            physics_prediction=physics_prediction,
            clean_interior_mask=clean_mask,
        )
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main()
