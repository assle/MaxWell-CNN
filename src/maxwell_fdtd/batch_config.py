"""Parameter-sweep batch configuration for first-version FDTD datasets.

Loads a batch YAML that references a base single-case ``FDTDConfig`` and expands a
controlled :term:`Parameter sweep` into validated ``Simulation case`` configs. The
expanded cases form one FDTD dataset written to a single multi-case HDF5 file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from maxwell_fdtd.config import FDTDConfig, validate_config


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    output: str


@dataclass(frozen=True)
class UniformSweep:
    min: float
    max: float
    count: int
    seed: int

    def values(self) -> np.ndarray:
        return np.random.default_rng(self.seed).uniform(self.min, self.max, self.count)


@dataclass(frozen=True)
class RangeSweep:
    start: float
    stop: float
    step: float

    def values(self) -> list[float]:
        # Range ``stop`` is inclusive.
        n = int(round((self.stop - self.start) / self.step)) + 1
        return [self.start + i * self.step for i in range(n)]


@dataclass(frozen=True)
class ValueSweep:
    values: tuple[float, ...]


@dataclass(frozen=True)
class BatchConfig:
    base_config: str
    dataset: DatasetConfig
    sweep: dict[str, UniformSweep | RangeSweep | ValueSweep]


@dataclass(frozen=True)
class ExpandedCase:
    case_id: int
    overrides: dict[str, float] = field(default_factory=dict)


def _build_sweep(spec: dict[str, Any]) -> UniformSweep | RangeSweep | ValueSweep:
    if "uniform" in spec:
        u = spec["uniform"]
        return UniformSweep(min=float(u["min"]), max=float(u["max"]), count=int(u["count"]), seed=int(u["seed"]))
    if "range" in spec:
        r = spec["range"]
        return RangeSweep(start=float(r["start"]), stop=float(r["stop"]), step=float(r["step"]))
    if "values" in spec:
        return ValueSweep(values=tuple(float(v) for v in spec["values"]))
    raise ValueError(f"unsupported sweep spec: {spec!r}")


def load_batch_config(path: str | Path) -> BatchConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    sweep = {dot_path: _build_sweep(spec) for dot_path, spec in raw["sweep"].items()}
    return BatchConfig(
        base_config=raw["base_config"],
        dataset=DatasetConfig(name=raw["dataset"]["name"], output=raw["dataset"]["output"]),
        sweep=sweep,
    )


# Supported config field dot paths for the first version, in canonical
# outer-to-inner expansion order.
CANONICAL_SWEEP_ORDER = (
    "lens.aperture_um",
    "source.wavelength_um",
    "source.incident_angle_deg",
    "materials.epsilon_lens",
)

_SUPPORTED_PATHS = set(CANONICAL_SWEEP_ORDER)


def _sweep_values(sweep: UniformSweep | RangeSweep | ValueSweep) -> list[float]:
    if isinstance(sweep, UniformSweep):
        return [float(v) for v in sweep.values()]
    if isinstance(sweep, RangeSweep):
        return sweep.values()
    return list(sweep.values)


def expand_batch_cases(batch: BatchConfig) -> list[ExpandedCase]:
    unsupported = set(batch.sweep) - _SUPPORTED_PATHS
    if unsupported:
        raise ValueError(f"unsupported sweep dot path(s): {sorted(unsupported)}")

    ordered_paths = [path for path in CANONICAL_SWEEP_ORDER if path in batch.sweep]
    value_lists = [_sweep_values(batch.sweep[p]) for p in ordered_paths]

    cases: list[ExpandedCase] = []
    case_id = 0
    for value_tuple in _cartesian_product(value_lists):
        overrides = dict(zip(ordered_paths, value_tuple))
        cases.append(ExpandedCase(case_id=case_id, overrides=overrides))
        case_id += 1
    return cases


def _cartesian_product(value_lists: list[list[float]]) -> list[tuple[float, ...]]:
    # Preserve input order; outer loop is the first list.
    rows: list[tuple[float, ...]] = [()]
    for values in value_lists:
        rows = [row + (v,) for row in rows for v in values]
    return rows


def _apply_override(config: FDTDConfig, dot_path: str, value: float) -> FDTDConfig:
    section_name, _, field_name = dot_path.partition(".")
    if not field_name:
        raise ValueError(f"unsupported sweep dot path: {dot_path!r}")
    section = getattr(config, section_name, None)
    if section is None or not hasattr(section, field_name):
        raise ValueError(f"unsupported sweep dot path: {dot_path!r}")
    new_section = replace(section, **{field_name: value})
    return replace(config, **{section_name: new_section})


def materialize_case_config(base: FDTDConfig, case: ExpandedCase) -> FDTDConfig:
    config = base
    for dot_path, value in case.overrides.items():
        config = _apply_override(config, dot_path, value)
    return config


def materialize_and_validate_cases(base: FDTDConfig, cases: list[ExpandedCase]) -> list[FDTDConfig]:
    materialized: list[FDTDConfig] = []
    for case in cases:
        config = materialize_case_config(base, case)
        try:
            validate_config(config)
        except ValueError as exc:
            raise ValueError(
                f"case_id={case.case_id} failed validation with overrides {case.overrides}: {exc}"
            ) from exc
        materialized.append(config)
    return materialized
