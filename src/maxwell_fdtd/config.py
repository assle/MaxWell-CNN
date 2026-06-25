from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


def _desc(en: str, zh: str) -> str:
    return f"{en} 中文：{zh}"


@dataclass(frozen=True)
class SimulationConfig:
    dimension: Literal["2D"] = field(metadata={"description": _desc("Fixed first-version simulation dimension.", "第一版固定为二维仿真。")})
    unit: Literal["um"] = field(metadata={"description": _desc("Coordinate and length unit for all geometry parameters.", "所有坐标和长度参数统一使用微米。")})
    domain_size_x_um: float = field(
        metadata={"description": _desc("Full Meep computational-cell width along x, including PML layers.", "完整 Meep computational cell 的 x 向总宽度，包含 PML。")}
    )
    domain_size_y_um: float = field(
        metadata={"description": _desc("Full Meep computational-cell height along y, including PML layers.", "完整 Meep computational cell 的 y 向总高度，包含 PML。")}
    )
    resolution: int = field(
        metadata={"description": _desc("Grid pixels per micrometer in x and y; dx = dy = 1 / resolution.", "x/y 方向每微米网格像素数；网格间距为 1 / resolution 微米。")}
    )
    pml_thickness_um: float = field(
        metadata={"description": _desc("PML absorbing-layer thickness on each cell side.", "computational cell 每一侧的 PML 吸收层厚度。")}
    )
    simulation_time: float = field(
        metadata={"description": _desc("Meep runtime duration in Meep time units, not physical seconds.", "Meep 归一化时间单位下的运行时长，不是物理秒。")}
    )


@dataclass(frozen=True)
class LensConfig:
    lens_type: Literal["symmetric_biconvex"] = field(
        metadata={"description": _desc("Fixed first-version lens family: symmetric biconvex.", "第一版固定为左右对称双凸透镜。")}
    )
    aperture_um: float = field(
        metadata={"description": _desc("Full usable lens aperture along y, not a half aperture.", "透镜沿 y 方向的完整通光口径，不是半口径。")}
    )
    center_thickness_um: float = field(
        metadata={"description": _desc("Maximum lens thickness along x on the lens centerline.", "透镜中心线处沿 x 方向的最大总厚度。")}
    )
    radius_of_curvature_um: float = field(
        metadata={"description": _desc("Shared circle radius for both curved lens surfaces.", "左右两个曲面共同使用的圆弧曲率半径。")}
    )
    lens_center_x_um: float = field(
        metadata={"description": _desc("Lens geometric-center x coordinate in the domain-centered coordinate system.", "域中心坐标系中的透镜几何中心 x 坐标。")}
    )
    lens_center_y_um: float = field(
        metadata={"description": _desc("Lens geometric-center y coordinate in the domain-centered coordinate system.", "域中心坐标系中的透镜几何中心 y 坐标。")}
    )


@dataclass(frozen=True)
class MaterialsConfig:
    epsilon_air: float = field(metadata={"description": _desc("Background relative permittivity.", "背景介质的无量纲相对介电常数。")})
    epsilon_lens: float = field(metadata={"description": _desc("Lens relative permittivity; must exceed epsilon_air.", "透镜介质的无量纲相对介电常数，必须大于 epsilon_air。")})


@dataclass(frozen=True)
class SourceConfig:
    wavelength_um: float = field(metadata={"description": _desc("Source wavelength in micrometers using the background-medium convention.", "按背景介质约定给定的光源波长，单位微米。")})
    main_direction: Literal["+x"] = field(metadata={"description": _desc("Fixed first-version main propagation direction.", "第一版固定主传播方向为 +x。")})
    incident_angle_deg: float = field(
        metadata={"description": _desc("Angle in degrees relative to +x; positive angles rotate toward +y.", "相对 +x 的入射角，正角度朝 +y 方向逆时针偏转。")}
    )
    amplitude: float = field(
        metadata={"description": _desc("Fixed normalized source amplitude for first-version datasets.", "第一版固定为 1.0 的归一化源振幅。")}
    )
    polarization: Literal["TMz"] = field(
        metadata={"description": _desc("Fixed 2D TMz polarization exporting Hx, Hy, and Ez.", "第一版固定为二维 TMz 极化，导出 Hx、Hy 和 Ez。")}
    )
    source_position_x_um: float | None = field(
        default=None,
        metadata={
            "description": _desc(
                "Optional source-plane x coordinate; defaults inside the left non-PML domain when omitted.",
                "可选光源平面 x 坐标；未配置时默认位于左侧非 PML 区域内。",
            )
        },
    )
    source_position_y_um: float = field(
        default=0.0,
        metadata={"description": _desc("Source-plane y coordinate, normally centered at 0 um.", "光源平面 y 坐标，通常居中为 0 微米。")},
    )


@dataclass(frozen=True)
class MonitorConfig:
    type: Literal["full_domain", "after_lens", "focal_region", "custom_box"] = field(
        metadata={"description": _desc("Monitor-region preset or explicit custom-box selector.", "监视区域 preset 或自定义矩形选择器。")}
    )
    margin_um: float | None = field(
        default=None,
        metadata={"description": _desc("Optional after-lens margin from the lens maximum x extent.", "after_lens 区域相对透镜最大 x 位置的可选右侧偏移。")},
    )
    center_x_um: float | None = field(default=None, metadata={"description": _desc("Focal-region center x coordinate.", "focal_region 的中心 x 坐标。")})
    center_y_um: float | None = field(default=None, metadata={"description": _desc("Focal-region center y coordinate.", "focal_region 的中心 y 坐标。")})
    size_x_um: float | None = field(default=None, metadata={"description": _desc("Focal-region width along x.", "focal_region 沿 x 方向的宽度。")})
    size_y_um: float | None = field(default=None, metadata={"description": _desc("Focal-region height along y.", "focal_region 沿 y 方向的高度。")})
    x_min_um: float | None = field(default=None, metadata={"description": _desc("Custom-box lower x boundary.", "custom_box 的 x 下边界。")})
    x_max_um: float | None = field(default=None, metadata={"description": _desc("Custom-box upper x boundary.", "custom_box 的 x 上边界。")})
    y_min_um: float | None = field(default=None, metadata={"description": _desc("Custom-box lower y boundary.", "custom_box 的 y 下边界。")})
    y_max_um: float | None = field(default=None, metadata={"description": _desc("Custom-box upper y boundary.", "custom_box 的 y 上边界。")})


@dataclass(frozen=True)
class OutputConfig:
    path: str = field(metadata={"description": _desc("Output HDF5 file path.", "输出 HDF5 文件路径。")})
    field_components: tuple[str, ...] = field(
        metadata={"description": _desc("Fixed exported physical components: Hx, Hy, Ez.", "固定导出的物理场分量：Hx、Hy、Ez。")}
    )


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
    if 2 * sim.pml_thickness_um >= sim.domain_size_x_um or 2 * sim.pml_thickness_um >= sim.domain_size_y_um:
        raise ValueError("pml_thickness_um must leave a positive non-PML physical domain")
    if sim.simulation_time <= 0:
        raise ValueError("simulation_time must be positive Meep time units")
    if lens.aperture_um <= 0:
        raise ValueError("aperture_um must be positive")
    if lens.center_thickness_um <= 0:
        raise ValueError("center_thickness_um must be positive")
    if lens.radius_of_curvature_um < lens.aperture_um / 2:
        raise ValueError("radius_of_curvature_um must be >= aperture_um / 2")
    sag = lens.radius_of_curvature_um - (lens.radius_of_curvature_um**2 - (lens.aperture_um / 2) ** 2) ** 0.5
    if lens.center_thickness_um < 2 * sag:
        raise ValueError("center_thickness_um must be >= 2 * sag for a valid biconvex lens")
    non_pml_x_min = -sim.domain_size_x_um / 2 + sim.pml_thickness_um
    non_pml_x_max = sim.domain_size_x_um / 2 - sim.pml_thickness_um
    non_pml_y_min = -sim.domain_size_y_um / 2 + sim.pml_thickness_um
    non_pml_y_max = sim.domain_size_y_um / 2 - sim.pml_thickness_um
    lens_left = lens.lens_center_x_um - lens.center_thickness_um / 2
    lens_right = lens.lens_center_x_um + lens.center_thickness_um / 2
    lens_bottom = lens.lens_center_y_um - lens.aperture_um / 2
    lens_top = lens.lens_center_y_um + lens.aperture_um / 2
    if not (
        non_pml_x_min <= lens_left <= lens_right <= non_pml_x_max
        and non_pml_y_min <= lens_bottom <= lens_top <= non_pml_y_max
    ):
        raise ValueError("the full lens extent must stay inside the non-PML physical domain")
    if mat.epsilon_air <= 0 or mat.epsilon_lens <= mat.epsilon_air:
        raise ValueError("epsilon_lens must be greater than epsilon_air and both must be positive")
    if source.wavelength_um <= 0:
        raise ValueError("wavelength_um must be positive")
    if source.amplitude != 1.0:
        raise ValueError("amplitude is fixed to 1.0 in the first version")
    source_x = resolved_source_position_x_um(config)
    if not (non_pml_x_min < source_x < lens_left):
        raise ValueError("source_position_x_um must be inside the non-PML domain and left of the lens")
    if not (non_pml_y_min <= source.source_position_y_um <= non_pml_y_max):
        raise ValueError("source_position_y_um must stay inside the non-PML domain")
    if config.output.field_components != ("Hx", "Hy", "Ez"):
        raise ValueError("field_components must be exactly [Hx, Hy, Ez]")


def resolved_source_position_x_um(config: FDTDConfig) -> float:
    if config.source.source_position_x_um is not None:
        return config.source.source_position_x_um
    return -config.simulation.domain_size_x_um / 2 + config.simulation.pml_thickness_um + 0.5
