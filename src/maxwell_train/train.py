"""Minimal training CLI for the first-version surrogate workflow.

Usage::

    python -m maxwell_train.train --config configs/train_unet_v1.yaml

Loads a training config, builds a parameter-held-out train/validation/test split
from the HDF5 dataset, fits training-side field-channel standardization on the
train split, trains a U-Net surrogate, and records per-epoch train/validation
metrics under a unique Training run directory (ADR-0006).

The first run is a supervised baseline by default (``lambda_physics = 0``); a
nonzero ``lambda_physics`` adds the full-domain Maxwell curl residual to the
loss. Every epoch evaluates the train and validation splits (no gradient updates)
and appends one train row and one validation row to ``metrics.jsonl`` and
``metrics.csv``. The best checkpoint is selected by the lowest validation
``relative_field_error_median`` and saved as ``best_validation.pt``; the final
model is saved as ``final.pt``. After training, the test split is evaluated
**only** for ``best_validation.pt`` and ``final.pt`` (test never drives model
selection and is never evaluated per epoch), and the results are written to
``summary.json``. When ``outputs.plot`` is true, paper-friendly plots are
generated once from the persisted ``metrics.jsonl`` and ``summary.json``.

No distributed training, hyperparameter search, experiment tracking, resume, or
masked residual. This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from maxwell_train.config import TrainConfig, load_train_config
from maxwell_train.dataset import HDF5FieldDataset
from maxwell_train.experiment import TrainingRun
from maxwell_train.input_channels import build_input_channels
from maxwell_train.losses import loss_components
from maxwell_train.metrics import evaluate_split
from maxwell_train.models.unet import UNet
from maxwell_train.physics import build_clean_interior_mask
from maxwell_train.standardization import FieldChannelStandardizer
from maxwell_train.splits import build_split


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a U-Net surrogate on a fixed-shape FDTD dataset."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to training YAML.")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    """Deterministic seed setup for python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _select_training_device() -> torch.device:
    """Use CUDA for training when PyTorch can see an NVIDIA GPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _materialize_split(
    dataset: HDF5FieldDataset,
    case_ids: np.ndarray,
    channels: list[str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """Build input tensors, raw field targets, and epsilon for a set of cases.

    Returns ``(inputs, fields_raw, epsilon, source_x_um, wavelength_um, resolution)``
    where ``inputs`` is ``[N, C, Ny, Nx]``, ``fields_raw``/``epsilon`` are
    ``[N, 6/1, Ny, Nx]``. The dataset is fixed-shape, so all cases share one grid.
    """
    rows = [dataset[int(cid)] for cid in case_ids]
    inputs = np.stack([build_input_channels(r, channels=channels) for r in rows], axis=0)
    fields = np.stack([r.fields for r in rows], axis=0)
    epsilon = np.stack([r.epsilon for r in rows], axis=0)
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
        wavelength_um,
        resolution,
    )


def _destandardize(fields: torch.Tensor, standardizer: FieldChannelStandardizer) -> torch.Tensor:
    """Inverse-transform a torch tensor back to raw FDTD scale, differentiably.

    Uses the standardizer's mean/std directly in torch so the autograd graph is
    preserved (the NumPy :meth:`inverse_transform` detaches). The transform is
    affine: ``raw = std * standardized + mean`` per channel, broadcast over any
    leading batch shape with the channel axis at position -3.
    """
    mean = torch.as_tensor(standardizer.mean, dtype=fields.dtype, device=fields.device)
    std = torch.as_tensor(standardizer.std, dtype=fields.dtype, device=fields.device)
    # std floor matches FieldChannelStandardizer._STD_FLOOR.
    std = std + 1e-12
    shape = [1] * fields.dim()
    shape[-3] = 6
    mean = mean.reshape(shape)
    std = std.reshape(shape)
    return fields * std + mean


def _collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    standardizer: FieldChannelStandardizer,
    *,
    device: torch.device,
    compute_loss: bool,
    lambda_data: float,
    lambda_physics: float,
    physics_loss: str,
    wavelength_um: float,
    resolution: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """Run one split through the model without gradient updates.

    Returns de-standardized raw-scale ``(predictions, targets, epsilon[N,Ny,Nx])``
    plus an optional clean-interior mask and a dict of mean loss components for the split
    (``total_loss``/``data_loss``/``physics_loss``). When ``compute_loss`` is
    False the loss dict is empty.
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
            inputs = inputs.to(device)
            fields_std = fields_std.to(device)
            epsilon_dev = epsilon.to(device)
            pred_std = model(inputs)
            pred_raw = _destandardize(pred_std, standardizer)
            target_raw = _destandardize(fields_std, standardizer)
            preds.append(pred_raw.cpu())
            targets_raw.append(target_raw.cpu())
            epsilons.append(epsilon.cpu())
            clean_mask_dev = None
            if len(batch) > 3:
                clean_mask_dev = batch[3].to(device)
                masks.append(batch[3].cpu())
            if compute_loss:
                total, data, physics = loss_components(
                    pred_std,
                    fields_std,
                    epsilon=epsilon_dev[:, 0],
                    wavelength_um=wavelength_um,
                    resolution=resolution,
                    lambda_data=lambda_data,
                    lambda_physics=lambda_physics,
                    physics_loss=physics_loss,
                    clean_interior_mask=clean_mask_dev,
                    physics_prediction=pred_raw,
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


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_train_config(args.config)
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
        case_ids = np.array([dataset[i].case_id for i in range(len(dataset))], dtype=np.int64)
        angles = np.array(
            [dataset[i].incident_angle_deg for i in range(len(dataset))], dtype=np.float64
        )
        split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=config.split)

        train_in, train_fields, train_eps, train_source_x, wavelength_um, resolution = _materialize_split(
            dataset, split.train, channels
        )
        if len(split.validation) > 0:
            val_in, val_fields, val_eps, val_source_x, _, _ = _materialize_split(
                dataset, split.validation, channels
            )
        else:
            val_in = val_fields = val_eps = val_source_x = None
        if len(split.test) > 0:
            test_in, test_fields, test_eps, test_source_x, _, _ = _materialize_split(
                dataset, split.test, channels
            )
        else:
            test_in = test_fields = test_eps = test_source_x = None

    # Fit standardization on the train split only (no leakage from val/test).
    standardizer = FieldChannelStandardizer.fit(train_fields.numpy())

    def _std(t: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(standardizer.transform(t.numpy())).float()

    train_inputs = train_in
    train_targets_std = _std(train_fields)
    train_epsilon = train_eps
    train_mask = _build_mask_if_enabled(
        config,
        train_epsilon,
        train_source_x,
        resolution=resolution,
    )
    train_tensors = [train_inputs, train_targets_std, train_epsilon]
    if train_mask is not None:
        train_tensors.append(train_mask)
    train_ds = TensorDataset(*train_tensors)
    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)

    def _make_loader(inputs, fields, epsilon, source_x):
        if inputs is None:
            return None
        targets_std = _std(fields)
        tensors = [inputs, targets_std, epsilon]
        mask = _build_mask_if_enabled(
            config,
            epsilon,
            source_x,
            resolution=resolution,
        )
        if mask is not None:
            tensors.append(mask)
        return DataLoader(TensorDataset(*tensors), batch_size=config.training.batch_size)

    val_loader = _make_loader(val_in, val_fields, val_eps, val_source_x)
    test_loader = _make_loader(test_in, test_fields, test_eps, test_source_x)

    model = UNet(
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        base_channels=config.model.base_channels,
        depth=config.model.depth,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    run.ensure_checkpoints_dir()
    best_metric: float | None = None
    best_epoch: int | None = None

    for epoch in range(1, config.training.epochs + 1):
        _train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            standardizer=standardizer,
            config=config,
            wavelength_um=wavelength_um,
            resolution=resolution,
            device=device,
        )

        # Evaluate train and validation splits without gradient updates; append
        # one row per split. Test is never evaluated per epoch.
        train_row = _evaluate_split_row(
            model,
            train_loader,
            standardizer=standardizer,
            config=config,
            epoch=epoch,
            split="train",
            wavelength_um=wavelength_um,
            resolution=resolution,
            device=device,
        )
        run.append_metric_row(train_row)

        if val_loader is not None:
            val_row = _evaluate_split_row(
                model,
                val_loader,
                standardizer=standardizer,
                config=config,
                epoch=epoch,
                split="validation",
                wavelength_um=wavelength_um,
                resolution=resolution,
                device=device,
            )
            run.append_metric_row(val_row)

            # Select best checkpoint by lowest validation median relative field
            # error (never test metrics). Save on improvement.
            val_metric = val_row["relative_field_error_median"]
            if val_metric is not None and (best_metric is None or val_metric < best_metric):
                best_metric = val_metric
                best_epoch = epoch
                _save_checkpoint(
                    run.best_validation_checkpoint_path,
                    model=model,
                    config=config,
                    standardizer=standardizer,
                    device=device,
                    epoch=epoch,
                    selection_metric=val_metric,
                )
        print(f"epoch {epoch}/{config.training.epochs}: wrote train/validation metrics")

    # Always save the final model. No periodic epoch_N checkpoints.
    final_epoch = config.training.epochs
    _save_checkpoint(
        run.final_checkpoint_path,
        model=model,
        config=config,
        standardizer=standardizer,
        device=device,
        epoch=final_epoch,
        selection_metric=None,
    )
    print(f"Wrote metrics: {run.metrics_jsonl_path}")

    # Evaluate the test split only for best_validation.pt and final.pt. The best
    # checkpoint is loaded from disk so it reflects the saved state.
    best_test_metrics = _evaluate_test_checkpoint(
        run.best_validation_checkpoint_path,
        test_loader,
        standardizer=standardizer,
        config=config,
        wavelength_um=wavelength_um,
        resolution=resolution,
        device=device,
    ) if run.best_validation_checkpoint_path.exists() else None

    final_test_metrics = _evaluate_test_checkpoint(
        run.final_checkpoint_path,
        test_loader,
        standardizer=standardizer,
        config=config,
        wavelength_um=wavelength_um,
        resolution=resolution,
        device=device,
    )

    summary = {
        "epochs": config.training.epochs,
        "device": str(device),
        "lambda_data": config.loss.lambda_data,
        "lambda_physics": config.loss.lambda_physics,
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


def _build_mask_if_enabled(
    config: TrainConfig,
    epsilon: torch.Tensor,
    source_x_um: torch.Tensor | None,
    *,
    resolution: int,
) -> torch.Tensor | None:
    metrics_mask = config.metrics.masked_physics_residual
    loss_mask = config.loss.masked_physics_residual
    if metrics_mask.enabled:
        mask_config = metrics_mask
    elif config.loss.physics_loss == "masked_curl":
        mask_config = loss_mask
    else:
        return None
    if source_x_um is None:
        raise ValueError("masked residual metrics require source_position_x_um")
    return build_clean_interior_mask(
        epsilon[:, 0],
        resolution=resolution,
        source_position_x_um=source_x_um,
        edge_exclusion_um=mask_config.edge_exclusion_um,
        source_exclusion_um=mask_config.source_exclusion_um,
        interface_exclusion_um=mask_config.interface_exclusion_um,
    )


def _train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    standardizer: FieldChannelStandardizer,
    config: TrainConfig,
    wavelength_um: float,
    resolution: int,
    device: torch.device,
) -> None:
    """One gradient descent epoch over the train split."""
    model.train()
    for batch in train_loader:
        inputs, targets_std, epsilon = batch[:3]
        inputs = inputs.to(device)
        targets_std = targets_std.to(device)
        epsilon = epsilon.to(device)
        clean_mask = batch[3].to(device) if len(batch) > 3 else None
        optimizer.zero_grad()
        pred_std = model(inputs)

        physics_prediction = None
        if config.loss.lambda_physics != 0.0 and config.loss.physics_loss != "none":
            physics_prediction = _destandardize(pred_std, standardizer)
        loss, _data, _physics = loss_components(
            pred_std,
            targets_std,
            epsilon=epsilon[:, 0],
            wavelength_um=wavelength_um,
            resolution=resolution,
            lambda_data=config.loss.lambda_data,
            lambda_physics=config.loss.lambda_physics,
            physics_loss=config.loss.physics_loss,
            clean_interior_mask=clean_mask,
            physics_prediction=physics_prediction,
        )
        loss.backward()
        optimizer.step()


def _evaluate_split_row(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    standardizer: FieldChannelStandardizer,
    config: TrainConfig,
    epoch: int,
    split: str,
    wavelength_um: float,
    resolution: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate one split and build a metrics row for ``metrics.jsonl``/csv.

    Computes loss components (no backward pass) and split-level field metrics on
    de-standardized raw-scale predictions and targets.
    """
    predictions, targets, epsilon, clean_mask, loss_metrics = _collect_predictions(
        model,
        loader,
        standardizer,
        device=device,
        compute_loss=True,
        lambda_data=config.loss.lambda_data,
        lambda_physics=config.loss.lambda_physics,
        physics_loss=config.loss.physics_loss,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    field_metrics = evaluate_split(
        predictions,
        targets,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
        clean_interior_mask=clean_mask,
    )
    return {
        "epoch": epoch,
        "split": split,
        **loss_metrics,
        **field_metrics,
    }


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    config: TrainConfig,
    standardizer: FieldChannelStandardizer,
    device: torch.device,
    epoch: int,
    selection_metric: float | None,
) -> None:
    """Save a checkpoint payload rich enough to reload and evaluate.

    ``selection_metric`` is the validation ``relative_field_error_median`` used
    to pick ``best_validation.pt`` (``None`` for ``final.pt``). State dicts are
    stored on CPU so checkpoints load on any device.
    """
    payload = {
        "model_state_dict": _to_cpu_state_dict(model.state_dict()),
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


def _to_cpu_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Move every tensor in a state dict to CPU so checkpoints are device-portable."""
    return {key: tensor.detach().cpu() for key, tensor in state_dict.items()}


def _load_model_from_checkpoint(
    path: Path,
    config: TrainConfig,
    *,
    device: torch.device,
) -> torch.nn.Module:
    """Rebuild and load a U-Net from a saved checkpoint."""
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


def _evaluate_test_checkpoint(
    path: Path,
    test_loader: DataLoader | None,
    *,
    standardizer: FieldChannelStandardizer,
    config: TrainConfig,
    wavelength_um: float,
    resolution: int,
    device: torch.device,
) -> dict[str, Any] | None:
    """Evaluate the test split for one saved checkpoint.

    Returns ``None`` when there is no test split. Computes loss components (no
    backward pass) and split-level field metrics on de-standardized raw-scale
    predictions and targets.
    """
    if test_loader is None:
        return None
    model = _load_model_from_checkpoint(path, config, device=device)
    predictions, targets, epsilon, clean_mask, loss_metrics = _collect_predictions(
        model,
        test_loader,
        standardizer,
        device=device,
        compute_loss=True,
        lambda_data=config.loss.lambda_data,
        lambda_physics=config.loss.lambda_physics,
        physics_loss=config.loss.physics_loss,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    field_metrics = evaluate_split(
        predictions,
        targets,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
        clean_interior_mask=clean_mask,
    )
    return {
        **loss_metrics,
        **field_metrics,
    }


if __name__ == "__main__":
    main()
