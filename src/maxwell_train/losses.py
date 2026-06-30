"""Supervised and physics-informed losses for the surrogate workflow.

First-version combined loss (plan Task 7):

    L = lambda_data * L_data + lambda_physics * L_maxwell_curl

``L_data`` is a mean-squared error over the 6 exported field channels.
``L_maxwell_curl`` is selected from the configured physics-loss family:
full-domain curl or clean-interior masked curl. When ``lambda_physics == 0`` or
``physics_loss == "none"`` the physics term is skipped entirely (no Meep, no
expensive residual) and the loss reduces to pure supervised MSE.

Predictions are expected in **raw FDTD scale**: if the model outputs standardized
fields, the caller must ``inverse_transform`` them before computing the physics
term (the supervised term can operate in either space as long as predictions and
targets match). This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

import torch

from maxwell_train.physics import masked_maxwell_curl_residual, maxwell_curl_residual


SUPPORTED_PHYSICS_LOSSES = {"none", "full_domain_curl", "masked_curl"}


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
    physics_loss: str = "full_domain_curl",
    clean_interior_mask: torch.Tensor | None = None,
    physics_prediction: torch.Tensor | None = None,
) -> torch.Tensor:
    """``lambda_data * L_data + lambda_physics * L_physics``.

    When ``lambda_physics == 0`` the curl residual is **not** computed, so the
    loss is exactly the supervised MSE scaled by ``lambda_data`` with no physics
    overhead. ``physics_loss`` selects ``none``, ``full_domain_curl``, or
    ``masked_curl``. ``epsilon``, ``wavelength_um`` and ``resolution`` are
    required only by the physics term but are part of the signature so callers
    always pass the full context.

    The supervised term uses ``prediction`` and ``target`` as given. The physics
    term uses ``physics_prediction`` when supplied, otherwise ``prediction``;
    that tensor must be in raw FDTD scale for the physics term to be physically
    meaningful.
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
    """Return ``(total_loss, data_loss, physics_loss)`` as separate scalars.

    ``data_loss`` is the supervised MSE in the prediction/target space (standardized
    space during training, matching the existing supervised baseline behaviour),
    averaged over the batch. The returned ``physics_loss`` is the mean selected
    Maxwell curl residual in raw FDTD scale; it is ``0.0`` (a detached scalar)
    when ``lambda_physics == 0`` or ``physics_loss == "none"`` so the physics
    path is skipped entirely. ``total_loss`` is ``lambda_data * data_loss +
    lambda_physics * physics_loss``.

    The same formula is used for train and validation. Validation callers must
    run this under ``torch.no_grad()`` so there is no backward pass.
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
    else:
        if clean_interior_mask is None:
            raise ValueError("clean_interior_mask is required for masked_curl loss")
        physics_term = masked_maxwell_curl_residual(
            physics_fields,
            epsilon=epsilon,
            wavelength_um=wavelength_um,
            resolution=resolution,
            mask=clean_interior_mask,
        )
    # maxwell_curl_residual returns a per-batch [B] tensor; average to a scalar
    # so it composes with the scalar supervised term.
    physics_term = physics_term.mean()
    total = lambda_data * data_term + lambda_physics * physics_term
    return total, data_term.detach(), physics_term.detach()
