"""Input-channel construction for the first-version surrogate.

Builds a ``[C, Ny, Nx]`` input tensor per simulation case from the raw HDF5 row.
The channel set is fixed for the first version (CONTEXT.md: incident-angle input
encoding, incident field prior): epsilon, wavelength, sin/cos incident-angle
constant maps, and the incident ``Ez`` plane-wave prior (real + imaginary).

All quantities stay in the FDTD dataset's normalized training units
(CONTEXT.md: Normalized training units): micrometre coordinates, Meep-style
``f = 1/lambda`` frequency, and relative permittivity values. No SI conversion.
This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from maxwell_train.dataset import DatasetRow

# First-version input channel vocabulary, matching config.py.
SUPPORTED_INPUT_CHANNELS = {
    "epsilon",
    "wavelength",
    "sin_incident_angle",
    "cos_incident_angle",
    "incident_ez_real",
    "incident_ez_imag",
}


def _sim_param(row: DatasetRow, key: str, default: float | None = None) -> float:
    value = row.params["simulation_params"].get(key, default)
    if value is None:
        raise ValueError(f"simulation_params missing required key {key!r}")
    return float(value)


def monitor_grid(row: DatasetRow) -> tuple[np.ndarray, np.ndarray]:
    """Return the exported monitor grid coordinates in micrometres.

    The first-version dataset exports the ``full_domain`` monitor: the non-PML
    box centered at the domain origin. Samples are cell-centered, spaced by
    ``dx = dy = 1/resolution`` um, so axis 0 (``y``) and axis 1 (``x``) of the
    exported ``[Ny, Nx]`` arrays correspond to these coordinate vectors.
    """
    sim = row.params["simulation_params"]
    resolution = float(sim["resolution"])

    nx = row.epsilon.shape[1]
    ny = row.epsilon.shape[0]
    dx = 1.0 / resolution
    dy = 1.0 / resolution

    # The exported grid is the non-PML box centered at the origin, sampled at the
    # Meep resolution spacing ``dx = dy = 1/resolution``. Meep may pad the stored
    # array with a boundary cell, so center ``nx``/``ny`` samples at spacing ``dx``
    # about the origin rather than deriving the span from the sample count; this
    # keeps the grid symmetric about the domain origin (domain-centered coords).
    x_um = ((np.arange(nx, dtype=np.float32) - (nx - 1) / 2.0) * dx)
    y_um = ((np.arange(ny, dtype=np.float32) - (ny - 1) / 2.0) * dy)
    return x_um, y_um


def incident_ez_prior(row: DatasetRow) -> tuple[np.ndarray, np.ndarray]:
    """Background incident ``Ez`` plane-wave prior over the monitor region.

    The incident wave is a unit-amplitude TMz plane wave launched from the source
    plane at ``x = source_position_x_um``, propagating along the wavevector
    ``k = k0 (cos theta, sin theta)`` where ``theta`` is the incident angle
    measured from ``+x`` toward ``+y`` (CONTEXT.md: Incident angle). In the
    background air medium ``k0 = 2*pi / wavelength_um`` (epsilon_air = 1.0). The
    phase reference is the source plane, so the prior has constant phase there:

        Ez_inc(x, y) = exp(i k0 (cos(theta) (x - x_src) + sin(theta) y))

    Returned as two real-valued ``(Ny, Nx)`` float32 maps: (real, imag), aligned
    to the same monitor grid as ``epsilon``/``fields``.
    """
    x_um, y_um = monitor_grid(row)
    theta = math.radians(row.incident_angle_deg)
    k0 = 2.0 * math.pi / row.wavelength_um
    x_src = _sim_param(row, "source_position_x_um")

    phase = k0 * (
        math.cos(theta) * (x_um[np.newaxis, :] - x_src)
        + math.sin(theta) * y_um[:, np.newaxis]
    )
    ez = np.exp(1j * phase).astype(np.complex64)
    return np.ascontiguousarray(ez.real, dtype=np.float32), np.ascontiguousarray(ez.imag, dtype=np.float32)


def _broadcast_constant(value: float, shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def build_input_channels(row: DatasetRow, *, channels: Iterable[str]) -> np.ndarray:
    """Stack the requested channels into a ``[C, Ny, Nx]`` float32 tensor."""
    channel_list = list(channels)
    unsupported = set(channel_list) - SUPPORTED_INPUT_CHANNELS
    if unsupported:
        raise ValueError(f"unsupported input channel(s): {sorted(unsupported)}")

    shape = row.epsilon.shape  # (Ny, Nx)
    layers: list[np.ndarray] = []
    for name in channel_list:
        if name == "epsilon":
            layers.append(row.epsilon.astype(np.float32, copy=True))
        elif name == "wavelength":
            layers.append(_broadcast_constant(row.wavelength_um, shape))
        elif name == "sin_incident_angle":
            layers.append(_broadcast_constant(math.sin(math.radians(row.incident_angle_deg)), shape))
        elif name == "cos_incident_angle":
            layers.append(_broadcast_constant(math.cos(math.radians(row.incident_angle_deg)), shape))
        elif name == "incident_ez_real":
            real, _ = incident_ez_prior(row)
            layers.append(real)
        elif name == "incident_ez_imag":
            _, imag = incident_ez_prior(row)
            layers.append(imag)
        else:  # pragma: no cover - guarded above
            raise ValueError(f"unsupported input channel: {name!r}")

    return np.stack(layers, axis=0).astype(np.float32)
