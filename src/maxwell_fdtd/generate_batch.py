"""第一版 FDTD 参数扫描的批量生成。

加载 batch 配置，把确定性的 :term:`Parameter sweep` 展开为已校验的 ``Simulation case`` 配置，经现有 Meep 后端运行，把每个成功 case 追加到一个多 case HDF5 文件（ADR-0003）。

默认运行仍为单进程顺序执行。传 ``--workers N`` 用多个 worker 进程做 FDTD 提取，而最终 HDF5 写入留在主进程。保持严格校验、无 resume、无覆盖：若目标 HDF5 已存在，命令在调用 Meep 前即失败。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from maxwell_fdtd.batch_config import (
    BatchConfig,
    ExpandedCase,
    RangeSweep,
    UniformSweep,
    ValueSweep,
    expand_batch_cases,
    load_batch_config,
    materialize_and_validate_cases,
)
from maxwell_fdtd.config import FDTDConfig, load_config
from maxwell_fdtd.generate import metadata_for_config
from maxwell_fdtd.hdf5 import HDF5DatasetWriter
from maxwell_fdtd.meep_backend import run_and_extract_fields


@dataclass(frozen=True)
class SimulationResult:
    case_id: int
    epsilon: object
    fields: object
    metadata: dict


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("workers must be >= 1")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a multi-case FDTD HDF5 dataset from a parameter sweep."
    )
    parser.add_argument("--batch-config", type=Path, required=True, help="Path to batch YAML.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Expand and validate cases, print a summary, and exit without running Meep or writing HDF5.",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="Number of worker processes used for FDTD extraction. Default: 1.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    batch = load_batch_config(args.batch_config)
    base = load_config(batch.base_config)
    cases = expand_batch_cases(batch)
    configs = materialize_and_validate_cases(base, cases)

    if args.dry_run:
        _print_dry_run_summary(batch, cases)
        return

    output_path = Path(batch.dataset.output)
    if output_path.exists():
        raise SystemExit(
            f"output already exists: {output_path}. Delete it manually before regenerating."
        )

    completed = _run_full(batch, configs, cases, output_path, workers=args.workers)
    print(f"Wrote HDF5 dataset: {output_path} ({completed} cases)")


def _run_full(
    batch: BatchConfig,
    configs: list[FDTDConfig],
    cases: list[ExpandedCase],
    output_path: Path,
    *,
    workers: int = 1,
    executor_factory: Callable[..., ProcessPoolExecutor] = ProcessPoolExecutor,
) -> int:
    with HDF5DatasetWriter(output_path, planned_case_count=len(configs)) as writer:
        for result in _iter_results(
            configs,
            cases,
            workers=workers,
            executor_factory=executor_factory,
        ):
            writer.append(
                epsilon=result.epsilon,
                fields=result.fields,
                metadata=result.metadata,
            )
            print(f"  case_id={result.case_id}/{len(configs) - 1} done")
    return writer.completed_count


def _iter_results(
    configs: list[FDTDConfig],
    cases: list[ExpandedCase],
    *,
    workers: int,
    executor_factory: Callable[..., ProcessPoolExecutor],
):
    tasks = list(zip(configs, cases))
    if workers == 1:
        for task in tasks:
            yield _run_case(task)
        return

    with executor_factory(max_workers=workers) as executor:
        yield from executor.map(_run_case, tasks)


def _run_case(task: tuple[FDTDConfig, ExpandedCase]) -> SimulationResult:
    config, case = task
    try:
        epsilon, fields = run_and_extract_fields(config)
    except Exception as exc:
        raise RuntimeError(f"case_id={case.case_id} failed during FDTD extraction") from exc
    return SimulationResult(
        case_id=case.case_id,
        epsilon=epsilon,
        fields=fields,
        metadata=metadata_for_config(config, case_id=case.case_id, geometry_id=case.geometry_id),
    )


def _print_dry_run_summary(batch: BatchConfig, cases) -> None:
    print(f"dataset: {batch.dataset.name}")
    print(f"output: {batch.dataset.output}")
    print(f"total_cases: {len(cases)}")

    if batch.sampling is not None:
        print(f"sampling: coverage count={batch.sampling.count} seed={batch.sampling.seed}")
        for param, rng in batch.sampling.parameters.items():
            print(f"  {param}: [{rng.min}, {rng.max}]")
        print("first_cases:")
        for case in cases[:5]:
            print(f"  case_id={case.case_id} geometry_id={case.geometry_id} {case.overrides}")
        return

    aperture = batch.sweep.get("lens.aperture_um")
    if isinstance(aperture, UniformSweep):
        print(
            f"aperture: uniform min={aperture.min} max={aperture.max} count={aperture.count} seed={aperture.seed}"
        )
    angle = batch.sweep.get("source.incident_angle_deg")
    if isinstance(angle, RangeSweep):
        angle_values = angle.values()
        print(
            f"incident_angle_deg: range {angle.start}..{angle.stop} step {angle.step} count={len(angle_values)}"
        )
    wavelength = batch.sweep.get("source.wavelength_um")
    if isinstance(wavelength, ValueSweep):
        print(f"wavelength_um: {list(wavelength.values)}")
    epsilon = batch.sweep.get("materials.epsilon_lens")
    if isinstance(epsilon, ValueSweep):
        print(f"epsilon_lens: {list(epsilon.values)}")

    print("first_cases:")
    for case in cases[:5]:
        print(f"  case_id={case.case_id} {case.overrides}")


if __name__ == "__main__":
    main()
