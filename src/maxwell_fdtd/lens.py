# src/maxwell_fdtd/lens.py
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
    # Each spherical surface's vertex lies on the optical axis at +/- half_thickness,
    # so its center of curvature is (radius - half_thickness) from the lens center.
    # (The brief's `+/- sag` offset placed the vertices at +/-(half_thickness + sag),
    #  which the |x| <= half_thickness clip then cut away, yielding a rectangle rather
    #  than a biconvex lens; the vertices must sit at +/- half_thickness instead.)
    left_center_x = -half_thickness + radius
    right_center_x = half_thickness - radius
    inside_aperture = np.abs(y_local) <= half_aperture
    right_of_left_surface = (x_local - left_center_x) ** 2 + y_local**2 <= radius**2
    left_of_right_surface = (x_local - right_center_x) ** 2 + y_local**2 <= radius**2
    # The two spherical surfaces already bound |x| <= half_thickness (their vertices),
    # so an explicit |x| <= half_thickness term is redundant; omitting it also avoids a
    # floating-point asymmetry where a non-antisymmetric grid straddles that flat edge.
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
