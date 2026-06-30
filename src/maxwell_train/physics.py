"""Maxwell curl residual for the TMz steady-state complex fields.

Reconstructs complex ``Hx``, ``Hy``, ``Ez`` from the exported real/imag field
channels and evaluates the first-order Maxwell curl residual by finite
differences. The residual is evaluated in the FDTD dataset's **normalized
training units** (CONTEXT.md: Normalized training units): micrometre
coordinates, Meep-style ``omega = 2*pi/lambda`` frequency, and relative
permittivity ``epsilon`` from the dataset. No SI constants (epsilon0, mu0, c0)
appear anywhere.

Convention: time-harmonic fields use ``exp(-i omega t)``, so the frequency-domain
Maxwell curl equations for the TMz polarization (fields ``Ez``, ``Hx``, ``Hy``,
non-magnetic ``mu = 1``) are:

    Faraday (x):   dEz/dy            =  i omega Hx
    Faraday (y):  -dEz/dx            =  i omega Hy
    Ampere  (z):   dHy/dx - dHx/dy   = -i omega epsilon Ez

The residual stacks the imbalance of these three relations over the exported
monitor region. **Clean-interior masking** (excluding source-plane neighborhoods,
monitor boundaries, and material-interface bands) is deferred to a future issue;
the first version uses the full-domain residual.

Field values must be supplied in **raw FDTD scale**: if a caller has standardized
predictions, it must ``inverse_transform`` them first (see
``FieldChannelStandardizer``). This module must not import the Meep backend
(ADR-0005).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# HDF5 field channel contract (CONTEXT.md: Field channel order).
_HX_REAL, _HX_IMAG, _HY_REAL, _HY_IMAG, _EZ_REAL, _EZ_IMAG = range(6)


def _width_um_to_cells(width_um: float, *, resolution: int) -> int:
    if width_um < 0:
        raise ValueError("mask exclusion widths must be non-negative")
    return int(math.ceil(float(width_um) * float(resolution)))


def build_clean_interior_mask(
    epsilon: torch.Tensor,
    *,
    resolution: int,
    source_position_x_um: float | torch.Tensor,
    edge_exclusion_um: float = 0.1,
    source_exclusion_um: float = 0.3,
    interface_exclusion_um: float = 0.1,
    min_valid_fraction: float = 0.01,
) -> torch.Tensor:
    """Boolean full-grid mask for clean-interior physics residual evaluation.

    The mask starts from the full-domain monitor grid and excludes monitor-edge
    bands, source-plane neighborhoods, and material-interface bands. Widths are
    supplied in micrometres and converted using the case's Meep resolution
    (pixels per micrometre). ``epsilon`` has shape ``[B, Ny, Nx]`` or
    ``[Ny, Nx]``; the return shape matches the batched/full-grid epsilon shape.
    """
    squeezed = False
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
        squeezed = True
    if epsilon.dim() != 3:
        raise ValueError(f"epsilon must have shape [B, Ny, Nx] or [Ny, Nx]; got {epsilon.shape}")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if not (0.0 <= min_valid_fraction <= 1.0):
        raise ValueError("min_valid_fraction must be in [0.0, 1.0]")

    batch, ny, nx = epsilon.shape
    edge_cells = _width_um_to_cells(edge_exclusion_um, resolution=resolution)
    source_cells = _width_um_to_cells(source_exclusion_um, resolution=resolution)
    interface_cells = _width_um_to_cells(interface_exclusion_um, resolution=resolution)

    mask = torch.ones((batch, ny, nx), dtype=torch.bool, device=epsilon.device)

    if edge_cells > 0:
        if edge_cells * 2 >= ny or edge_cells * 2 >= nx:
            mask[:] = False
        else:
            mask[:, :edge_cells, :] = False
            mask[:, -edge_cells:, :] = False
            mask[:, :, :edge_cells] = False
            mask[:, :, -edge_cells:] = False

    if source_cells > 0:
        x_um = (
            torch.arange(nx, dtype=torch.float32, device=epsilon.device)
            - (nx - 1) / 2.0
        ) / float(resolution)
        source_x = torch.as_tensor(
            source_position_x_um, dtype=torch.float32, device=epsilon.device
        ).reshape(-1)
        if source_x.numel() == 1:
            source_x = source_x.expand(batch)
        if source_x.numel() != batch:
            raise ValueError(
                f"source_position_x_um must be scalar or length {batch}; got {source_x.numel()}"
            )
        source_columns = torch.argmin(torch.abs(x_um[None, :] - source_x[:, None]), dim=1)
        cols = torch.arange(nx, device=epsilon.device)
        source_band = torch.abs(cols[None, :] - source_columns[:, None]) <= source_cells
        mask &= ~source_band[:, None, :]

    if interface_cells > 0:
        interface = torch.zeros_like(mask)
        changed_y = epsilon[:, 1:, :] != epsilon[:, :-1, :]
        interface[:, 1:, :] |= changed_y
        interface[:, :-1, :] |= changed_y
        changed_x = epsilon[:, :, 1:] != epsilon[:, :, :-1]
        interface[:, :, 1:] |= changed_x
        interface[:, :, :-1] |= changed_x
        kernel = 2 * interface_cells + 1
        interface_band = F.max_pool2d(
            interface.float().unsqueeze(1),
            kernel_size=kernel,
            stride=1,
            padding=interface_cells,
        ).squeeze(1) > 0
        mask &= ~interface_band

    valid_counts = mask.flatten(1).sum(dim=1)
    min_valid_points = max(1, int(math.ceil(ny * nx * min_valid_fraction)))
    if bool((valid_counts < min_valid_points).any()):
        raise ValueError(
            "clean-interior mask has too few valid points; reduce exclusion widths "
            f"or inspect source/interface geometry (minimum {min_valid_points})"
        )

    if squeezed:
        return mask.squeeze(0)
    return mask


def reconstruct_complex_fields(fields: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct complex ``Hx``, ``Hy``, ``Ez`` from a real-valued field tensor.

    ``fields`` has shape ``[B, 6, Ny, Nx]`` (or ``[6, Ny, Nx]``) in the HDF5
    channel order ``hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag``.
    Returns three complex64 tensors of shape ``[B, Ny, Nx]`` (or ``[Ny, Nx]``).
    """
    if fields.dim() == 3:
        hx = torch.complex(fields[_HX_REAL], fields[_HX_IMAG])
        hy = torch.complex(fields[_HY_REAL], fields[_HY_IMAG])
        ez = torch.complex(fields[_EZ_REAL], fields[_EZ_IMAG])
    elif fields.dim() == 4:
        hx = torch.complex(fields[:, _HX_REAL], fields[:, _HX_IMAG])
        hy = torch.complex(fields[:, _HY_REAL], fields[:, _HY_IMAG])
        ez = torch.complex(fields[:, _EZ_REAL], fields[:, _EZ_IMAG])
    else:
        raise ValueError(f"fields must have 3 or 4 dims; got {fields.dim()}")
    return hx.to(torch.complex64), hy.to(torch.complex64), ez.to(torch.complex64)


def finite_difference_x(f: torch.Tensor, *, dx: float) -> torch.Tensor:
    """Central finite difference along the last (x) axis: df/dx.

    Accepts real or complex tensors of shape ``[..., Ny, Nx]``. Returns
    ``[..., Ny, Nx-2]`` (one-cell shrink on each x-side).
    """
    if f.shape[-1] < 3:
        raise ValueError(f"need at least 3 points along x; got {f.shape[-1]}")
    return (f[..., 2:] - f[..., :-2]) / (2.0 * dx)


def finite_difference_y(f: torch.Tensor, *, dy: float) -> torch.Tensor:
    """Central finite difference along the second-to-last (y) axis: df/dy.

    Accepts real or complex tensors of shape ``[..., Ny, Nx]``. Returns
    ``[..., Ny-2, Nx]`` (one-cell shrink on each y-side).
    """
    if f.shape[-2] < 3:
        raise ValueError(f"need at least 3 points along y; got {f.shape[-2]}")
    return (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * dy)


def maxwell_curl_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """First-order Maxwell curl residual (full-domain) in normalized training units.

    Args:
        fields: ``[B, 6, Ny, Nx]`` (or ``[6, Ny, Nx]``) raw-scale real/imag field
            channels. Must be de-standardized before this call.
        epsilon: ``[B, Ny, Nx]`` (or ``[Ny, Nx]``) relative-permittivity map.
        wavelength_um: source wavelength in micrometres (background-medium
            convention); ``omega = 2*pi/lambda``.
        resolution: Meep grid resolution (pixels per um); ``dx = dy = 1/resolution``.

    Returns:
        A ``[B]`` tensor of mean-squared residual magnitudes per batch element
        (a scalar if the input is unbatched). Lower is more Maxwell-consistent;
        an exact plane-wave solution in a homogeneous medium is ~0 up to
        finite-difference discretization.
    """
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)

    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )

    residual_sq = _curl_residual_squared(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )

    per_batch = residual_sq.flatten(1).mean(dim=1)

    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def masked_maxwell_curl_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Maxwell curl residual aggregated only over clean-interior mask points.

    ``mask`` is a boolean full-grid tensor with the same ``[B, Ny, Nx]`` (or
    ``[Ny, Nx]``) shape as ``epsilon``. The finite-difference residual lives on
    the common interior ``[1:-1, 1:-1]`` region, so the same crop is applied to
    the mask before aggregation.
    """
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )
    if mask.shape != epsilon.shape:
        raise ValueError(f"mask {mask.shape} and epsilon {epsilon.shape} must match")

    residual_sq = _curl_residual_squared(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    interior_mask = mask[:, 1:-1, 1:-1].to(dtype=torch.bool, device=residual_sq.device)
    if interior_mask.shape != residual_sq.shape:
        raise ValueError(
            f"cropped mask {interior_mask.shape} and residual {residual_sq.shape} must match"
        )
    valid_counts = interior_mask.flatten(1).sum(dim=1)
    if bool((valid_counts == 0).any()):
        raise ValueError("clean-interior mask has no valid finite-difference residual points")
    masked_sum = (residual_sq * interior_mask).flatten(1).sum(dim=1)
    per_batch = masked_sum / valid_counts.to(dtype=residual_sq.dtype)

    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def _curl_residual_squared(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """Per-grid-point squared curl residual on the common FD interior."""
    dx = 1.0 / float(resolution)
    omega = 2.0 * math.pi / float(wavelength_um)
    # Meep normalized units: non-magnetic mu = 1.
    hx, hy, ez = reconstruct_complex_fields(fields)
    eps = epsilon.to(torch.complex64)

    # Central differences shrink the differenced axis by 2 cells (a derivative at
    # index i uses i-1 and i+1). Each curl relation is exact on the interior
    # [1:-1] of its differenced axis. Align all three on the common
    # [B, Ny-2, Nx-2] region by cropping the non-differenced axis of each
    # derivative and cropping both axes of the raw fields.
    def _both(t: torch.Tensor) -> torch.Tensor:
        return t[:, 1:-1, 1:-1]

    def _x_only(t: torch.Tensor) -> torch.Tensor:  # derivative shrank y, crop x
        return t[:, :, 1:-1]

    def _y_only(t: torch.Tensor) -> torch.Tensor:  # derivative shrank x, crop y
        return t[:, 1:-1, :]

    # Faraday: i*omega*Hx = dEz/dy,  i*omega*Hy = -dEz/dx
    dEz_dy = _x_only(finite_difference_y(ez, dy=dx))   # [B, Ny-2, Nx-2]
    dEz_dx = _y_only(finite_difference_x(ez, dx=dx))   # [B, Ny-2, Nx-2]

    r_hx = dEz_dy - 1j * omega * _both(hx)
    r_hy = -dEz_dx - 1j * omega * _both(hy)

    # Ampere: -i*omega*epsilon*Ez = dHy/dx - dHx/dy
    dHy_dx = _y_only(finite_difference_x(hy, dx=dx))   # [B, Ny-2, Nx-2]
    dHx_dy = _x_only(finite_difference_y(hx, dy=dx))   # [B, Ny-2, Nx-2]
    r_ez = dHy_dx - dHx_dy + 1j * omega * _both(eps) * _both(ez)

    # Per-batch mean squared magnitude across the three curl relations.
    residual_sq = (r_hx.abs() ** 2 + r_hy.abs() ** 2 + r_ez.abs() ** 2)
    return residual_sq
