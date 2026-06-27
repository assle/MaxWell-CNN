"""Minimal training CLI for the first-version surrogate workflow.

Usage::

    python -m maxwell_train.train --config configs/train_unet_v1.yaml

Loads a training config, builds a parameter-held-out train/validation/test split
from the HDF5 dataset, fits training-side field-channel standardization on the
train split, trains a U-Net surrogate, and writes a checkpoint plus a metrics
JSON that reports both the supervised field error and the Maxwell curl residual.

The first run is a supervised baseline by default (``lambda_physics = 0``); a
nonzero ``lambda_physics`` adds the full-domain Maxwell curl residual to the
loss. Evaluation always reports the physics residual, even for the baseline.

No distributed training, hyperparameter search, experiment tracking, resume, or
masked residual. This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from maxwell_train.config import TrainConfig, load_train_config
from maxwell_train.dataset import HDF5FieldDataset
from maxwell_train.input_channels import build_input_channels
from maxwell_train.metrics import evaluate_split, summarize_metrics
from maxwell_train.models.unet import UNet
from maxwell_train.physics import maxwell_curl_residual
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """Build input tensors, raw field targets, and epsilon for a set of cases.

    Returns ``(inputs, fields_raw, epsilon, wavelength_um, resolution)`` where
    ``inputs`` is ``[N, C, Ny, Nx]``, ``fields_raw``/``epsilon`` are ``[N, 6/1, Ny, Nx]``.
    The dataset is fixed-shape, so all cases share one grid.
    """
    rows = [dataset[int(cid)] for cid in case_ids]
    inputs = np.stack([build_input_channels(r, channels=channels) for r in rows], axis=0)
    fields = np.stack([r.fields for r in rows], axis=0)
    epsilon = np.stack([r.epsilon for r in rows], axis=0)
    wavelength_um = float(rows[0].wavelength_um)
    resolution = int(rows[0].params["simulation_params"]["resolution"])
    return (
        torch.from_numpy(inputs).float(),
        torch.from_numpy(fields).float(),
        torch.from_numpy(epsilon).float().unsqueeze(1),  # [N,1,Ny,Nx]
        wavelength_um,
        resolution,
    )


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    standardizer: FieldChannelStandardizer,
    *,
    wavelength_um: float,
    resolution: int,
    lambda_data: float,
    lambda_physics: float,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a split: de-standardize predictions and compute metrics.

    Metrics are reported in raw FDTD scale.
    """
    model.eval()
    preds, targets, epsilons = [], [], []
    with torch.no_grad():
        for inputs, fields_std, epsilon in loader:
            inputs = inputs.to(device)
            fields_std = fields_std.to(device)
            pred_std = model(inputs)
            # De-standardize predictions and targets back to raw scale for
            # physically meaningful supervised error and curl residual.
            pred_raw = _destandardize(pred_std, standardizer)
            target_raw = _destandardize(fields_std, standardizer)
            preds.append(pred_raw.cpu())
            targets.append(target_raw.cpu())
            epsilons.append(epsilon.cpu())
    predictions = torch.cat(preds, dim=0)
    targets_all = torch.cat(targets, dim=0)
    epsilon_all = torch.cat(epsilons, dim=0)[:, 0]  # [N, Ny, Nx]
    return evaluate_split(
        predictions,
        targets_all,
        epsilon=epsilon_all,
        wavelength_um=wavelength_um,
        resolution=resolution,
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


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_train_config(args.config)
    run_training(config)


def run_training(config: TrainConfig) -> None:
    set_seed(config.training.seed)
    device = _select_training_device()
    print(f"Using training device: {device}")

    channels = list(config.inputs.channels)

    with HDF5FieldDataset(config.dataset.path) as dataset:
        case_ids = np.array([dataset[i].case_id for i in range(len(dataset))], dtype=np.int64)
        angles = np.array(
            [dataset[i].incident_angle_deg for i in range(len(dataset))], dtype=np.float64
        )
        split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=config.split)

        train_in, train_fields, train_eps, wavelength_um, resolution = _materialize_split(
            dataset, split.train, channels
        )
        if len(split.validation) > 0:
            val_in, val_fields, val_eps, _, _ = _materialize_split(dataset, split.validation, channels)
        else:
            val_in = val_fields = val_eps = None
        if len(split.test) > 0:
            test_in, test_fields, test_eps, _, _ = _materialize_split(dataset, split.test, channels)
        else:
            test_in = test_fields = test_eps = None

    # Fit standardization on the train split only (no leakage from val/test).
    standardizer = FieldChannelStandardizer.fit(train_fields.numpy())

    def _std(t: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(standardizer.transform(t.numpy())).float()

    train_inputs = train_in
    train_targets_std = _std(train_fields)
    train_epsilon = train_eps
    train_ds = TensorDataset(train_inputs, train_targets_std, train_epsilon)
    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)

    def _make_loader(inputs, fields, epsilon):
        if inputs is None:
            return None
        targets_std = _std(fields)
        return DataLoader(TensorDataset(inputs, targets_std, epsilon), batch_size=config.training.batch_size)

    val_loader = _make_loader(val_in, val_fields, val_eps)
    test_loader = _make_loader(test_in, test_fields, test_eps)

    model = UNet(
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        base_channels=config.model.base_channels,
        depth=config.model.depth,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate)

    for _epoch in range(config.training.epochs):
        model.train()
        for inputs, targets_std, epsilon in train_loader:
            inputs = inputs.to(device)
            targets_std = targets_std.to(device)
            epsilon = epsilon.to(device)
            optimizer.zero_grad()
            pred_std = model(inputs)

            # Supervised term: MSE in standardized space (consistent regardless of
            # lambda_physics). The physics term needs raw-scale predictions, so it
            # is added separately only when lambda_physics > 0 (skipped otherwise,
            # keeping the baseline path cheap and grad-clean).
            loss = config.loss.lambda_data * torch.mean((pred_std - targets_std) ** 2)
            if config.loss.lambda_physics != 0.0:
                pred_raw = _destandardize(pred_std, standardizer)
                physics_term = maxwell_curl_residual(
                    pred_raw,
                    epsilon=epsilon[:, 0],
                    wavelength_um=wavelength_um,
                    resolution=resolution,
                ).mean()
                loss = loss + config.loss.lambda_physics * physics_term
            loss.backward()
            optimizer.step()

    # Save a checkpoint (final model) in the configured directory.
    checkpoint_dir = Path(config.outputs.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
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
        },
        checkpoint_path,
    )

    # Evaluate. Physics residual is always reported, even for the baseline.
    split_metrics: dict[str, dict[str, float]] = {}
    if val_loader is not None:
        split_metrics["validation"] = _evaluate(
            model, val_loader, standardizer,
            wavelength_um=wavelength_um, resolution=resolution,
            lambda_data=config.loss.lambda_data, lambda_physics=config.loss.lambda_physics,
            device=device,
        )
    if test_loader is not None:
        split_metrics["test"] = _evaluate(
            model, test_loader, standardizer,
            wavelength_um=wavelength_um, resolution=resolution,
            lambda_data=config.loss.lambda_data, lambda_physics=config.loss.lambda_physics,
            device=device,
        )

    metrics = summarize_metrics(
        split_metrics,
        lambda_data=config.loss.lambda_data,
        lambda_physics=config.loss.lambda_physics,
    )
    metrics["epochs"] = config.training.epochs
    metrics["train_cases"] = int(len(split.train))
    metrics["validation_cases"] = int(len(split.validation))
    metrics["test_cases"] = int(len(split.test))
    metrics["device"] = str(device)

    metrics_path = Path(config.outputs.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote checkpoint: {checkpoint_path}")
    print(f"Wrote metrics: {metrics_path}")


if __name__ == "__main__":
    main()
