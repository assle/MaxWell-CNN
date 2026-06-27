"""Training-side channel standardization for exported field channels.

Standardization is a reversible, training-only scaling of each exported field
channel using dataset-level statistics. It does **not** rewrite the HDF5 field
values: raw fields stay in their original FDTD scale (CONTEXT.md: Training-side
channel standardization). The standardizer only owns in-memory mean/std arrays
and the forward/inverse transforms.

Statistics are dataset-level and per channel (not per sample): each of the six
field channels gets its own mean and standard deviation computed over every
sample and grid point in the dataset. A later physics-residual module can call
``inverse_transform`` to map a model's standardized prediction back to raw FDTD
scale before substituting it into the Maxwell equations.

This module must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# The stable HDF5 field-channel contract (CONTEXT.md: Field channel order).
FIELD_CHANNEL_ORDER = (
    "hx_real",
    "hx_imag",
    "hy_real",
    "hy_imag",
    "ez_real",
    "ez_imag",
)
_NUM_CHANNELS = len(FIELD_CHANNEL_ORDER)

# Floor added to std before division so a constant (zero-variance) channel
# standardizes to zero instead of producing NaN/Inf. Kept tiny relative to real
# field scales; reversibility is exact because inverse_transform multiplies back.
_STD_FLOOR = 1e-12


def _as_fields_array(source: Any) -> np.ndarray:
    """Coerce a fields array or a dataset-like source into a [N, 6, Ny, Nx] array."""
    if isinstance(source, np.ndarray):
        return source

    # Dataset-like: supports __len__ and __getitem__ returning an object with .fields.
    try:
        n = len(source)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            "fit() expects a fields array [N, 6, Ny, Nx] or a dataset-like object "
            "supporting __len__/__getitem__"
        ) from exc

    rows = [np.asarray(source[i].fields) for i in range(n)]
    if not rows:
        raise ValueError("cannot fit a standardizer on an empty dataset")
    return np.stack(rows, axis=0)


@dataclass(frozen=True)
class FieldChannelStandardizer:
    """Reversible per-channel standardizer for the 6 exported field channels."""

    mean: np.ndarray  # [6]
    std: np.ndarray  # [6]
    field_component_order: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        if mean.shape != (_NUM_CHANNELS,):
            raise ValueError(
                f"mean must have shape ({_NUM_CHANNELS},); got {mean.shape}"
            )
        if std.shape != (_NUM_CHANNELS,):
            raise ValueError(
                f"std must have shape ({_NUM_CHANNELS},); got {std.shape}"
            )
        order = self.field_component_order if self.field_component_order is not None else FIELD_COMPONENT_ORDER
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)
        object.__setattr__(self, "field_component_order", tuple(order))

    @classmethod
    def fit(cls, source: Any) -> "FieldChannelStandardizer":
        """Fit dataset-level per-channel mean/std from fields [N, 6, Ny, Nx].

        ``source`` may be a NumPy array or a dataset-like object exposing
        ``__len__``/``__getitem__`` where each item has a ``.fields`` attribute
        (e.g. an :class:`~maxwell_train.dataset.HDF5FieldDataset`).
        """
        fields = _as_fields_array(source)
        if fields.ndim != 4 or fields.shape[1] != _NUM_CHANNELS:
            raise ValueError(
                f"fields must have shape [N, {_NUM_CHANNELS}, Ny, Nx]; got {fields.shape}"
            )

        # Per-channel statistics over every sample and grid point: flatten the
        # spatial and case axes, leaving the 6 channel axis.
        per_channel = fields.reshape(fields.shape[0], _NUM_CHANNELS, -1)
        mean = per_channel.mean(axis=(0, 2))
        std = per_channel.std(axis=(0, 2))
        return cls(mean=mean, std=std, field_component_order=FIELD_CHANNEL_ORDER)

    def transform(self, fields: np.ndarray) -> np.ndarray:
        """Standardize fields in place-safe fashion: returns a new array.

        Accepts any leading batch shape, e.g. ``[N, 6, Ny, Nx]`` or ``[6, Ny, Nx]``.
        """
        fields = np.asarray(fields, dtype=np.float32)
        if fields.shape[-3] != _NUM_CHANNELS:
            raise ValueError(
                f"fields channel axis must be {_NUM_CHANNELS}; got {fields.shape}"
            )
        mean = self.mean.reshape(*([1] * (fields.ndim - 3)), _NUM_CHANNELS, 1, 1)
        std = self.std.reshape(*([1] * (fields.ndim - 3)), _NUM_CHANNELS, 1, 1)
        return (fields - mean) / (std + _STD_FLOOR)

    def inverse_transform(self, fields: np.ndarray) -> np.ndarray:
        """Map standardized fields back to raw FDTD scale.

        Physics-residual code uses this to de-standardize a model's prediction
        before substituting it into the Maxwell equations.
        """
        fields = np.asarray(fields, dtype=np.float32)
        if fields.shape[-3] != _NUM_CHANNELS:
            raise ValueError(
                f"fields channel axis must be {_NUM_CHANNELS}; got {fields.shape}"
            )
        mean = self.mean.reshape(*([1] * (fields.ndim - 3)), _NUM_CHANNELS, 1, 1)
        std = self.std.reshape(*([1] * (fields.ndim - 3)), _NUM_CHANNELS, 1, 1)
        return fields * (std + _STD_FLOOR) + mean

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for checkpoint/metrics artifacts."""
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "field_component_order": list(self.field_component_order),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldChannelStandardizer":
        order = tuple(data.get("field_component_order", FIELD_CHANNEL_ORDER))
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)
        if mean.shape != (_NUM_CHANNELS,) or std.shape != (_NUM_CHANNELS,):
            raise ValueError(
                f"mean/std must each have length {_NUM_CHANNELS}"
            )
        return cls(mean=mean, std=std, field_component_order=order)
