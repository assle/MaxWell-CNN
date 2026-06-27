"""Supervised and physics-informed losses for the surrogate workflow.

First-version combined loss (plan Task 7):

    L = lambda_data * L_data + lambda_physics * L_maxwell_curl

``L_data`` is a mean-squared error over the 6 exported field channels.
``L_maxwell_curl`` is the full-domain first-order Maxwell curl residual from
:mod:`maxwell_train.physics`, evaluated in normalized training units. When
``lambda_physics == 0`` the physics term is skipped entirely (no Meep, no
expensive residual) and the loss reduces to pure supervised MSE.

Predictions are expected in **raw FDTD scale**: if the model outputs standardized
fields, the caller must ``inverse_transform`` them before computing the physics
term (the supervised term can operate in either space as long as predictions and
targets match). This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

import torch

from maxwell_train.physics import maxwell_curl_residual


def supervised_field_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean-squared error over the 6 field channels.

    Both tensors have shape ``[B, 6, Ny, Nx]``. Returns a scalar.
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
) -> torch.Tensor:
    """``lambda_data * L_data + lambda_physics * L_maxwell_curl``.

    When ``lambda_physics == 0`` the curl residual is **not** computed, so the
    loss is exactly the supervised MSE scaled by ``lambda_data`` with no physics
    overhead. ``epsilon``, ``wavelength_um`` and ``resolution`` are required only
    by the physics term but are part of the signature so callers always pass the
    full context.

    ``prediction`` must be in raw FDTD scale for the physics term to be physically
    meaningful; de-standardize standardized model outputs first.
    """
    data_term = supervised_field_loss(prediction, target)
    if lambda_physics == 0.0:
        return lambda_data * data_term

    physics_term = maxwell_curl_residual(
        prediction,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    # maxwell_curl_residual returns a per-batch [B] tensor; average to a scalar
    # so it composes with the scalar supervised term.
    physics_term = physics_term.mean()
    return lambda_data * data_term + lambda_physics * physics_term
