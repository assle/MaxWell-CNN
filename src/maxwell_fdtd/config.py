# src/maxwell_fdtd/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    dimension: Literal["2D"]
    unit: Literal["um"]
    domain_size_x_um: float
    domain_size_y_um: float
    resolution: int
    pml_thickness_um: float
    simulation_time: float


@dataclass(frozen=True)
class LensConfig:
    lens_type: Literal["symmetric_biconvex"]
    aperture_um: float
    center_thickness_um: float
    radius_of_curvature_um: float
    lens_center_x_um: float
    lens_center_y_um: float


@dataclass(frozen=True)
class MaterialsConfig:
    epsilon_air: float
    epsilon_lens: float


@dataclass(frozen=True)
class SourceConfig:
    wavelength_um: float
    main_direction: Literal["+x"]
    incident_angle_deg: float
    amplitude: float
    polarization: Literal["TMz"]


@dataclass(frozen=True)
class MonitorConfig:
    type: Literal["full_domain", "after_lens", "focal_region", "custom_box"]
    margin_um: float | None = None
    center_x_um: float | None = None
    center_y_um: float | None = None
    size_x_um: float | None = None
    size_y_um: float | None = None
    x_min_um: float | None = None
    x_max_um: float | None = None
    y_min_um: float | None = None
    y_max_um: float | None = None


@dataclass(frozen=True)
class OutputConfig:
    path: str
    field_components: tuple[str, ...]


@dataclass(frozen=True)
class FDTDConfig:
    simulation: SimulationConfig
    lens: LensConfig
    materials: MaterialsConfig
    source: SourceConfig
    monitor: MonitorConfig
    output: OutputConfig


def load_config(path: str | Path) -> FDTDConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = FDTDConfig(
        simulation=SimulationConfig(**raw["simulation"]),
        lens=LensConfig(**raw["lens"]),
        materials=MaterialsConfig(**raw["materials"]),
        source=SourceConfig(**raw["source"]),
        monitor=MonitorConfig(**raw["monitor"]),
        output=OutputConfig(path=raw["output"]["path"], field_components=tuple(raw["output"]["field_components"])),
    )
    validate_config(config)
    return config


def validate_config(config: FDTDConfig) -> None:
    sim = config.simulation
    lens = config.lens
    mat = config.materials
    source = config.source
    if sim.domain_size_x_um <= 0 or sim.domain_size_y_um <= 0:
        raise ValueError("domain sizes must be positive")
    if sim.resolution <= 0:
        raise ValueError("resolution must be positive pixels per um")
    if sim.pml_thickness_um <= 0:
        raise ValueError("pml_thickness_um must be positive")
    if lens.aperture_um <= 0:
        raise ValueError("aperture_um must be positive")
    if lens.center_thickness_um <= 0:
        raise ValueError("center_thickness_um must be positive")
    if lens.radius_of_curvature_um < lens.aperture_um / 2:
        raise ValueError("radius_of_curvature_um must be >= aperture_um / 2")
    sag = lens.radius_of_curvature_um - (lens.radius_of_curvature_um**2 - (lens.aperture_um / 2) ** 2) ** 0.5
    if lens.center_thickness_um < 2 * sag:
        raise ValueError("center_thickness_um must be >= 2 * sag for a valid biconvex lens")
    if mat.epsilon_air <= 0 or mat.epsilon_lens <= mat.epsilon_air:
        raise ValueError("epsilon_lens must be greater than epsilon_air and both must be positive")
    if source.wavelength_um <= 0:
        raise ValueError("wavelength_um must be positive")
    if source.amplitude != 1.0:
        raise ValueError("amplitude is fixed to 1.0 in the first version")
    if config.output.field_components != ("Hx", "Hy", "Ez"):
        raise ValueError("field_components must be exactly [Hx, Hy, Ez]")
