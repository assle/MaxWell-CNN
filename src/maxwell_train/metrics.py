"""Evaluation metrics for the surrogate workflow.

Reports the supervised field error, the Maxwell curl residual, and the
paper-facing relative field error so a supervised baseline
(``lambda_physics = 0``) is still evaluated against the physics residual.
Split-level summaries (mean, median, p90, max) are derived from per-case values
in memory and never written per-case (ADR-0006). All metrics are computed on raw
FDTD-scale fields; callers de-standardize predictions first.

This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from maxwell_train.physics import masked_maxwell_curl_residual, maxwell_curl_residual

# Stable HDF5 field-channel contract (CONTEXT.md: Field channel order).
FIELD_COMPONENT_ORDER: tuple[str, ...] = (
    "hx_real",
    "hx_imag",
    "hy_real",
    "hy_imag",
    "ez_real",
    "ez_imag",
)

# Numerical floor for the relative-error denominator to avoid 0/0 on zero targets.
_RELATIVE_ERROR_EPS = 1e-12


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


def relative_field_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = _RELATIVE_ERROR_EPS,
) -> float:
    """Full-field L2 relative error over all six exported channels (raw scale).

    ``relative_field_error = ||pred - target||_2 / (||target||_2 + eps)``

    Operates over all six field channels and the full spatial field of a single
    simulation case (``[6, Ny, Nx]``). A batched ``[N, 6, Ny, Nx]`` tensor is
    treated as one case for a single global ratio; for per-case values use
    :func:`relative_field_error_per_case`.

    Returns a JSON-clean Python float.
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
    """Per-case relative field error for a batched ``[N, 6, Ny, Nx]`` split.

    Returns an ``[N]`` NumPy array of JSON-clean Python floats, one relative
    field error per simulation case. Per-case rows are kept in memory only long
    enough to compute split summaries (ADR-0006); callers discard them afterward.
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
    """Per-channel relative field error for a single case (``[6, Ny, Nx]``).

    For each channel ``c``: ``||pred_c - target_c||_2 / (||target_c||_2 + eps)``
    over the channel's full spatial field. Channel keys follow the stable HDF5
    field channel order: ``hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag``.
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
    """Per-case, per-channel relative field error for a batched split.

    Returns an ``[N, C]`` NumPy array of JSON-clean floats where ``C`` is the
    number of channels. Used to build per-channel split summaries.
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
    """Summarize per-case metric values: mean, median, p90, max.

    Per-case rows are not persisted (ADR-0006); they live only long enough to
    compute these split-level summaries. Returns JSON-safe floats. An empty input
    yields a summary of all-``None`` values so callers never crash on an empty
    split.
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
    """Per-channel split summaries from an ``[N, C]`` per-case array.

    Returns ``{channel: split_summary(...)}`` with ``mean/median/p90/max`` per
    channel. Empty splits yield per-channel ``None`` summaries.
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
    clean_interior_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute split-level metrics for one split.

    Returns the existing ``supervised_field_error`` and ``physics_residual``
    plus the paper-facing ``relative_field_error`` summary
    (``{mean, median, p90, max}``) and a per-channel relative field error
    summary. Relative error is computed per case in memory, summarized, and the
    per-case rows are discarded (ADR-0006).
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
    """Mean clean-interior Maxwell curl residual over a batch of raw fields."""
    residual = masked_maxwell_curl_residual(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
        mask=mask,
    )
    return float(residual.detach().mean())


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
    """Coerce a single-case field tensor to ``[6, Ny, Nx]`` with shape validation."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {prediction.shape} and target {target.shape} must match"
        )
    if prediction.dim() == 4:
        # A single-case [1, 6, Ny, Nx] squeezed to [6, Ny, Nx].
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
    if prediction.shape[0] != 6:
        raise ValueError(
            f"relative_field_error expects 6 field channels; got {prediction.shape[0]}"
        )
    return prediction.detach(), target.detach()


def _as_batched_case_tensors(
    predictions: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coerce field tensors to ``[N, 6, Ny, Nx]`` with shape validation."""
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
    if predictions.shape[1] != 6:
        raise ValueError(
            f"relative field error expects 6 field channels; got {predictions.shape[1]}"
        )
    return predictions.detach(), targets.detach()
