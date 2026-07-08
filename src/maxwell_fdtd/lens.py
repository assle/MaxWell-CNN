from __future__ import annotations

import numpy as np

from maxwell_fdtd.config import LensConfig


def lens_sag_um(aperture_um: float, radius_of_curvature_um: float) -> float:
    half_aperture = aperture_um / 2.0
    return radius_of_curvature_um - np.sqrt(radius_of_curvature_um**2 - half_aperture**2)


def coordinate_grid(
    domain_size_x_um: float,
    domain_size_y_um: float,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    nx = int(round(domain_size_x_um * resolution))
    ny = int(round(domain_size_y_um * resolution))
    x = (np.arange(nx, dtype=np.float32) + 0.5) / resolution - domain_size_x_um / 2.0
    y = (np.arange(ny, dtype=np.float32) + 0.5) / resolution - domain_size_y_um / 2.0
    return np.meshgrid(x, y)


def biconvex_mask(x_um: np.ndarray, y_um: np.ndarray, lens: LensConfig) -> np.ndarray:
    x_local = x_um - lens.lens_center_x_um
    y_local = y_um - lens.lens_center_y_um
    half_aperture = lens.aperture_um / 2.0
    half_thickness = lens.center_thickness_um / 2.0
    radius = lens.radius_of_curvature_um
    # 每个球面的顶点位于光轴上 +/- half_thickness 处，
    # 故其曲率中心距透镜中心 (radius - half_thickness)。
    # （brief 中 `+/- sag` 偏移把顶点放在 +/-(half_thickness + sag)，
    #  随后 |x| <= half_thickness 裁剪将其切掉，得到矩形而非双凸透镜；
    #  顶点应位于 +/- half_thickness。）
    left_center_x = -half_thickness + radius
    right_center_x = half_thickness - radius
    inside_aperture = np.abs(y_local) <= half_aperture
    right_of_left_surface = (x_local - left_center_x) ** 2 + y_local**2 <= radius**2
    left_of_right_surface = (x_local - right_center_x) ** 2 + y_local**2 <= radius**2
    # 两个球面已由其顶点限定 |x| <= half_thickness，
    # 故显式的 |x| <= half_thickness 项冗余；省略它还可避免非反对称网格横跨该平边
    # 时的浮点不对称。
    return inside_aperture & right_of_left_surface & left_of_right_surface


def rasterize_epsilon(
    *,
    domain_size_x_um: float,
    domain_size_y_um: float,
    resolution: int,
    lens: LensConfig,
    epsilon_air: float,
    epsilon_lens: float,
) -> np.ndarray:
    xx, yy = coordinate_grid(domain_size_x_um, domain_size_y_um, resolution)
    epsilon = np.full(xx.shape, epsilon_air, dtype=np.float32)
    epsilon[biconvex_mask(xx, yy, lens)] = np.float32(epsilon_lens)
    return epsilon
