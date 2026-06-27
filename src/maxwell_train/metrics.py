"""Evaluation metrics for the surrogate workflow.

Reports both the supervised field error and the Maxwell curl residual so a
supervised baseline (``lambda_physics = 0``) is still evaluated against the
physics residual. All metrics are computed on raw FDTD-scale fields; callers
de-standardize predictions first.

This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from maxwell_train.physics import maxwell_curl_residual


def supervised_field_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Root-mean-squared error over the 6 field channels (raw scale).

    Reported as an RMSE so it shares units with the field magnitudes and is easy
    to compare against the physics residual.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {prediction.shape} and target {target.shape} must match"
        )
    mse = torch.mean((prediction - target) ** 2).detach()
    return float(torch.sqrt(mse))


def mean_physics_residual(
    prediction: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> float:
    """Mean Maxwell curl residual magnitude over a batch of raw-scale predictions.

    Always computable, even when ``lambda_physics = 0`` during training.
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
) -> dict[str, float]:
    """Compute the supervised error and physics residual for one split."""
    return {
        "supervised_field_error": supervised_field_error(predictions, targets),
        "physics_residual": mean_physics_residual(
            predictions,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
        ),
    }


def summarize_metrics(
    split_metrics: dict[str, dict[str, float]],
    *,
    lambda_data: float,
    lambda_physics: float,
) -> dict[str, Any]:
    """Build the top-level metrics dict written to ``metrics_path``.

    Top-level keys mirror the test/eval contract: ``supervised_field_error`` and
    ``physics_residual`` report the test split, while per-split breakdowns live
    under their split names. Loss weights are recorded for reproducibility.
    """
    summary: dict[str, Any] = {
        "lambda_data": float(lambda_data),
        "lambda_physics": float(lambda_physics),
    }
    for split_name, metrics in split_metrics.items():
        summary[split_name] = metrics

    # Convenience top-level keys pointing at the test split (the held-out
    # evaluation the plan's checklist keys on).
    if "test" in split_metrics:
        summary["supervised_field_error"] = split_metrics["test"]["supervised_field_error"]
        summary["physics_residual"] = split_metrics["test"]["physics_residual"]
    elif split_metrics:
        first = next(iter(split_metrics.values()))
        summary["supervised_field_error"] = first["supervised_field_error"]
        summary["physics_residual"] = first["physics_residual"]

    # JSON-fy any numpy scalars that may have slipped in.
    return _json_clean(summary)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (float, int)) and not isinstance(obj, bool):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    return obj
