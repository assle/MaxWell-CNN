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

# HDF5 field channel contract (CONTEXT.md: Field channel order).
_HX_REAL, _HX_IMAG, _HY_REAL, _HY_IMAG, _EZ_REAL, _EZ_IMAG = range(6)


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
    per_batch = residual_sq.flatten(1).mean(dim=1)

    if squeezed:
        return per_batch.squeeze(0)
    return per_batch
