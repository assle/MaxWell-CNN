from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from maxwell_fdtd.config import load_config
from maxwell_fdtd.hdf5 import write_hdf5_case
from maxwell_fdtd.meep_backend import run_and_extract_fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one 2D biconvex-lens FDTD HDF5 sample with Meep.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--output", type=Path, default=None, help="Override output.path from YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    epsilon, fields = run_and_extract_fields(config)
    output_path = args.output or Path(config.output.path)
    write_hdf5_case(
        output_path,
        epsilon=epsilon,
        fields=fields,
        metadata={
            "wavelength_um": config.source.wavelength_um,
            "incident_angle_deg": config.source.incident_angle_deg,
            "lens_params": asdict(config.lens),
            "simulation_params": asdict(config.simulation),
        },
    )
    print(f"Wrote HDF5 sample: {output_path}")


if __name__ == "__main__":
    main()
