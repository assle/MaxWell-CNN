"""2D 双凸透镜的 Meep FDTD 后端。

所有 ``import meep`` 都延迟到函数体内，使本模块在无 PyMeep 的机器（如开发环境）上也能干净 import。真正的 Meep 运行仅在装了 PyMeep 的环境（Step 5，``maxwell-fdtd`` conda env）执行；本地时 Meep 相关 test 被跳过。
"""
from __future__ import annotations

import cmath
import math

import numpy as np

from maxwell_fdtd.config import FDTDConfig, resolved_source_position_x_um
from maxwell_fdtd.lens import biconvex_mask
from maxwell_fdtd.monitor import resolve_monitor_region


def build_simulation(config: FDTDConfig):
    import meep as mp

    sim_cfg = config.simulation
    lens = config.lens
    monitor_box = resolve_monitor_region(config.monitor, sim_cfg, lens)

    # --- 通过 Python 侧 epsilon 函数构造精确双凸透镜。 ---
    # Meep 1.33 不接受 ``mp.material_function`` 实例作为 Block 材质
    # （structure 初始化会抛 "Expected a Medium, a Material Grid, a
    # function, or a filename"）。版本兼容且可运行的构造方式是普通的
    # ``epsilon_func``，在每个格点采样：committed biconvex_mask 内为 epsilon_lens，
    # 外为 epsilon_air。``default_material`` 保持为普通空气 Medium 作为兜底。
    # 这是 batch 生成原样复用的可信单 case 构造语义（ADR-0004）。
    def epsilon_func(r) -> float:
        # biconvex_mask 按数组操作；把标量点包成 (1, 1)。
        x = np.asarray([[r.x]], dtype=np.float32)
        y = np.asarray([[r.y]], dtype=np.float32)
        inside = bool(biconvex_mask(x, y, lens)[0, 0])
        return config.materials.epsilon_lens if inside else config.materials.epsilon_air

    cell = mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, 0)
    pml_layers = [mp.PML(sim_cfg.pml_thickness_um)]
    frequency = 1.0 / config.source.wavelength_um
    theta = np.deg2rad(config.source.incident_angle_deg)
    k_point = mp.Vector3(np.cos(theta), np.sin(theta), 0)
    # 倾斜平面波：给均匀振幅线源加横向相位坡度 amp_func = exp(i k_y y)，
    # k_y = k0 sin(theta)、k0 = 2 pi / wavelength_um（背景空气 epsilon_air = 1.0）。
    # k_point 在四边 PML 全包时只启用复值场模式、不能偏转均匀源；相位坡度才真正让
    # 入射角改变场（ADR-0014）。相位参考与训练侧 incident_field_prior 一致：源平面
    # 处入射 Ez = exp(i k_y y)，二者拆分散射场时精确对齐。
    k_y = (2.0 * math.pi / config.source.wavelength_um) * math.sin(theta)

    def amp_func(r):
        return cmath.exp(1j * k_y * r.y)

    source_center_x = resolved_source_position_x_um(config)
    sources = [
        mp.Source(
            src=mp.ContinuousSource(frequency=frequency),
            component=mp.Ez,
            center=mp.Vector3(source_center_x, config.source.source_position_y_um, 0),
            size=mp.Vector3(0, sim_cfg.domain_size_y_um - 2 * sim_cfg.pml_thickness_um, 0),
            amplitude=config.source.amplitude,
            amp_func=amp_func,
        )
    ]
    simulation = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=[],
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
