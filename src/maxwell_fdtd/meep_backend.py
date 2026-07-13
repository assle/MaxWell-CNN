"""2D 双凸透镜的 Meep FDTD 后端。

所有 ``import meep`` 都延迟到函数体内，使本模块在无 PyMeep 的机器（如开发环境）上也能干净 import。真正的 Meep 运行仅在装了 PyMeep 的环境（Step 5，``maxwell-fdtd`` conda env）执行；本地时 Meep 相关 test 被跳过。
"""
from __future__ import annotations

import cmath
import math

import numpy as np

from maxwell_fdtd.config import FDTDConfig, resolved_source_position_x_um
from maxwell_fdtd.lens import biconvex_mask, pillar_centers_y, pillar_widths
from maxwell_fdtd.monitor import resolve_monitor_region


def build_simulation(config: FDTDConfig):
    import meep as mp

    sim_cfg = config.simulation
    lens = config.lens
    monitor_box = resolve_monitor_region(config.monitor, sim_cfg, lens)

    # --- 材料几何构造 ---
    # 十三柱透镜（ADR-0019）每根柱子都是轴对齐矩形（固定 x 区间 + 居中的 y
    # 宽度，见 lens.thirteen_pillar_mask），直接建成 Meep 原生 Block 几何对象：
    # Meep 在 C++ 内构建结构并自动应用亚像素平滑（eps_averaging 默认 True），
    # 避免逐像素 Python epsilon_func 回调带来的 set_epsilon 瓶颈。详见
    # docs/reports/2026-07-13-fdtd-sample-generation-speedup.md 方法 1。
    # 旧的双凸透镜（biconvex）是曲面、无简单 Block 表示，保留 epsilon_func 路径
    # （ADR-0004 可信单 case 构造语义）。
    geometry: list = []
    epsilon_func = None
    if lens.lens_type == "thirteen_pillar":
        lens_material = mp.Medium(epsilon=config.materials.epsilon_lens)
        widths = pillar_widths(lens.pillar_min_width_um, lens.pillar_max_width_um)
        centers = pillar_centers_y(lens.pillar_pitch_um)
        pillar_x_center = lens.fiber_end_anchor_x_um + lens.pillar_length_um / 2.0
        for width, cy in zip(widths, centers):
            geometry.append(
                mp.Block(
                    size=mp.Vector3(lens.pillar_length_um, float(width), mp.inf),
                    center=mp.Vector3(pillar_x_center, float(cy), 0),
                    material=lens_material,
                )
            )
    else:
        def epsilon_func(r) -> float:
            # mask 函数按数组操作；把标量点包成 (1, 1)。
            x = np.asarray([[r.x]], dtype=np.float32)
            y = np.asarray([[r.y]], dtype=np.float32)
            inside = bool(biconvex_mask(x, y, lens)[0, 0])
            return config.materials.epsilon_lens if inside else config.materials.epsilon_air

    cell = mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, 0)
    pml_layers = [mp.PML(sim_cfg.pml_thickness_um)]
    frequency = 1.0 / config.source.wavelength_um
    source_center_x = resolved_source_position_x_um(config)
    source_size_y = sim_cfg.domain_size_y_um - 2 * sim_cfg.pml_thickness_um

    if config.source.source_type == "fiber_gaussian":
        # 固定光纤出射高斯光源（ADR-0019）：无入射角、无相位斜坡。
        # 横向振幅包络 E(y) = exp(-(y / (MFD/2))^2)，TMz/Ez 极化。
        # k_point 沿 +x 以启用复值场模式（与 theta=0 的 legacy 路径一致）。
        k_point = mp.Vector3(1, 0, 0)
        sigma = config.source.mfd_um / 2.0

        def amp_func(r):
            return cmath.exp(-((r.y / sigma) ** 2))
    else:
        # Legacy 倾斜平面波（ADR-0014）：给均匀振幅线源加横向相位坡度
        # amp_func = exp(i k_y y)，k_y = k0 sin(theta)，
        # k0 = 2 pi / wavelength_um（背景空气 epsilon_air = 1.0）。
        # k_point 在四边 PML 全包时只启用复值场模式、不能偏转均匀源；相位坡度才真正让
        # 入射角改变场。相位参考与训练侧 incident_field_prior 一致：源平面
        # 处入射 Ez = exp(i k_y y)，二者拆分散射场时精确对齐。
        theta = np.deg2rad(config.source.incident_angle_deg)
        k_point = mp.Vector3(np.cos(theta), np.sin(theta), 0)
        k_y = (2.0 * math.pi / config.source.wavelength_um) * math.sin(theta)

        def amp_func(r):
            return cmath.exp(1j * k_y * r.y)

    sources = [
        mp.Source(
            src=mp.ContinuousSource(frequency=frequency),
            component=mp.Ez,
            center=mp.Vector3(source_center_x, config.source.source_position_y_um, 0),
            size=mp.Vector3(0, source_size_y, 0),
            amplitude=config.source.amplitude,
            amp_func=amp_func,
        )
    ]
    simulation = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=sources,
        resolution=sim_cfg.resolution,
        k_point=k_point,
        default_material=mp.Medium(epsilon=config.materials.epsilon_air),
        epsilon_func=epsilon_func,
        dimensions=2,
    )
    return simulation, monitor_box


def run_and_extract_fields(config: FDTDConfig) -> tuple[np.ndarray, np.ndarray]:
    import meep as mp

    simulation, monitor_box = build_simulation(config)
    simulation.run(until=config.simulation.simulation_time)
    center = mp.Vector3(monitor_box.center_x_um, monitor_box.center_y_um, 0)
    size = mp.Vector3(monitor_box.size_x_um, monitor_box.size_y_um, 0)
    epsilon = np.asarray(simulation.get_array(center=center, size=size, component=mp.Dielectric), dtype=np.float32).T
    hx = np.asarray(simulation.get_array(center=center, size=size, component=mp.Hx, cmplx=True)).T
    hy = np.asarray(simulation.get_array(center=center, size=size, component=mp.Hy, cmplx=True)).T
    ez = np.asarray(simulation.get_array(center=center, size=size, component=mp.Ez, cmplx=True)).T
    fields = np.stack(
        [hx.real, hx.imag, hy.real, hy.imag, ez.real, ez.imag],
        axis=0,
    ).astype(np.float32)
    return epsilon, fields
