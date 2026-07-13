"""第一版 FDTD 数据集的参数扫描（parameter sweep）批配置。

加载一个引用基础单 case ``FDTDConfig`` 的 batch YAML，把受控的 :term:`Parameter sweep` 展开为已校验的 ``Simulation case`` 配置。展开后的 case 构成一份 FDTD dataset，写入单个多 case HDF5 文件。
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
class CoverageRange:
    min: float
    max: float


@dataclass(frozen=True)
class CoverageSampling:
    """可复现均匀覆盖采样（ADR-0019）。

    用 Latin-hypercube 风格在每个参数的 [min, max] 范围内均匀选取 ``count`` 个
    几何变体，而非笛卡尔积。固定 ``seed`` 保证可复现。
    """
    count: int
    seed: int
    parameters: dict[str, CoverageRange]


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
        # Range 的 ``stop`` 是包含的（闭区间）。
        n = int(round((self.stop - self.start) / self.step)) + 1
        return [self.start + i * self.step for i in range(n)]


@dataclass(frozen=True)
class ValueSweep:
    values: tuple[float, ...]


@dataclass(frozen=True)
class BatchConfig:
    base_config: str
    dataset: DatasetConfig
    sweep: dict[str, UniformSweep | RangeSweep | ValueSweep] = field(default_factory=dict)
    sampling: CoverageSampling | None = None


@dataclass(frozen=True)
class ExpandedCase:
    case_id: int
    overrides: dict[str, float] = field(default_factory=dict)
    geometry_id: int | None = None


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
    sweep = {
        dot_path: _build_sweep(spec)
        for dot_path, spec in raw.get("sweep", {}).items()
    }
    sampling = None
    if "sampling" in raw:
        s = raw["sampling"]
        sampling = CoverageSampling(
            count=int(s["count"]),
            seed=int(s["seed"]),
            parameters={
                param: CoverageRange(min=float(r["min"]), max=float(r["max"]))
                for param, r in s["parameters"].items()
            },
        )
    return BatchConfig(
        base_config=raw["base_config"],
        dataset=DatasetConfig(name=raw["dataset"]["name"], output=raw["dataset"]["output"]),
        sweep=sweep,
        sampling=sampling,
    )


# 第一版支持的配置字段 dot path，按规范的外层到内层展开顺序。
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


def _latin_hypercube_sample(rng: np.random.Generator, n_samples: int, n_dims: int) -> np.ndarray:
    """Latin-hypercube 采样：每维分成 n_samples 个等宽分层，每分层恰好取一个中点。"""
    result = np.empty((n_samples, n_dims), dtype=np.float64)
    for d in range(n_dims):
        strata = (np.arange(n_samples) + 0.5) / n_samples
        result[:, d] = strata[rng.permutation(n_samples)]
    return result


def _is_valid_pillar_geometry(overrides: dict[str, float]) -> bool:
    """检查十三柱几何约束：min_width <= max_width 且 pitch > max_width。"""
    min_w = overrides.get("lens.pillar_min_width_um")
    max_w = overrides.get("lens.pillar_max_width_um")
    pitch = overrides.get("lens.pillar_pitch_um")
    if min_w is not None and max_w is not None and min_w > max_w:
        return False
    if pitch is not None and max_w is not None and pitch <= max_w:
        return False
    return True


def expand_coverage_cases(batch: BatchConfig) -> list[ExpandedCase]:
    """用 LHS 风格采样展开 coverage 采样为已校验的 case 列表。"""
    sampling = batch.sampling
    if sampling is None:
        raise ValueError("expand_coverage_cases requires a sampling config")
    ordered_paths = list(sampling.parameters.keys())
    lows = np.array([sampling.parameters[p].min for p in ordered_paths], dtype=np.float64)
    highs = np.array([sampling.parameters[p].max for p in ordered_paths], dtype=np.float64)
    rng = np.random.default_rng(sampling.seed)

    n = sampling.count
    ndim = len(ordered_paths)
    unit = _latin_hypercube_sample(rng, n, ndim)
    samples = lows + unit * (highs - lows)

    max_retries = 200
    for i in range(n):
        overrides = dict(zip(ordered_paths, samples[i].tolist()))
        retries = 0
        while not _is_valid_pillar_geometry(overrides) and retries < max_retries:
            for d in range(ndim):
                samples[i, d] = rng.uniform(lows[d], highs[d])
            overrides = dict(zip(ordered_paths, samples[i].tolist()))
            retries += 1
        if retries >= max_retries:
            raise ValueError(
                f"could not generate valid geometry for case {i} after {max_retries} retries"
            )

    cases: list[ExpandedCase] = []
    for i in range(n):
        overrides = dict(zip(ordered_paths, samples[i].tolist()))
        cases.append(ExpandedCase(case_id=i, overrides=overrides, geometry_id=i))
    return cases


def expand_batch_cases(batch: BatchConfig) -> list[ExpandedCase]:
    if batch.sampling is not None:
        return expand_coverage_cases(batch)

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
    # 保持输入顺序；外层循环是第一个 list。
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
