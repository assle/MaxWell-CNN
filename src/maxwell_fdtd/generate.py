from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from maxwell_fdtd.config import FDTDConfig, load_config, resolved_source_position_x_um
from maxwell_fdtd.hdf5 import write_hdf5_case
from maxwell_fdtd.meep_backend import run_and_extract_fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one 2D biconvex-lens FDTD HDF5 sample with Meep.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--output", type=Path, default=None, help="Override output.path from YAML.")
    return parser.parse_args()


def metadata_for_config(
    config: FDTDConfig,
    *,
    case_id: int | None = None,
    geometry_id: int | None = None,
) -> dict[str, Any]:
    """构造单 case 与 batch writer 共用的 per-case metadata dict。

    schema 级常量保持为标量，由 HDF5 writer 提升为文件级属性；per-case 标量按列式分组（ADR-0003）。``case_id`` / ``geometry_id`` 仅 batch 行包含。
    """
    metadata: dict[str, Any] = {
        "wavelength_um": config.source.wavelength_um,
        "incident_angle_deg": config.source.incident_angle_deg,
        "lens_params": asdict(config.lens),
        "simulation_params": {
            "domain_size_x_um": config.simulation.domain_size_x_um,
            "domain_size_y_um": config.simulation.domain_size_y_um,
            "resolution": config.simulation.resolution,
            "pml_thickness_um": config.simulation.pml_thickness_um,
            "simulation_time": config.simulation.simulation_time,
            "source_position_x_um": resolved_source_position_x_um(config),
            "source_position_y_um": config.source.source_position_y_um,
            "monitor_type": config.monitor.type,
        },
        "material_params": asdict(config.materials),
        "coordinate_unit": config.simulation.unit,
        "simulation_dim": config.simulation.dimension,
        "polarization": config.source.polarization,
    }
    if case_id is not None:
        metadata["case_id"] = case_id
    if geometry_id is not None:
        metadata["geometry_id"] = geometry_id
    return metadata


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    epsilon, fields = run_and_extract_fields(config)
    output_path = args.output or Path(config.output.path)
    write_hdf5_case(
        output_path,
        epsilon=epsilon,
        fields=fields,
        metadata=metadata_for_config(config),
    )
    print(f"Wrote HDF5 sample: {output_path}")


if __name__ == "__main__":
    main()
