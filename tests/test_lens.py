# tests/test_lens.py
import numpy as np

from maxwell_fdtd.config import LensConfig
from maxwell_fdtd.lens import biconvex_mask, lens_sag_um, rasterize_epsilon


def test_lens_sag_matches_geometry_formula():
    sag = lens_sag_um(aperture_um=4.0, radius_of_curvature_um=4.0)

    assert round(sag, 6) == round(4.0 - (4.0**2 - 2.0**2) ** 0.5, 6)


def test_biconvex_mask_is_symmetric_about_x_and_y_axes():
    lens = LensConfig(
        lens_type="symmetric_biconvex",
        aperture_um=4.0,
        center_thickness_um=1.2,
        radius_of_curvature_um=4.0,
        lens_center_x_um=0.0,
        lens_center_y_um=0.0,
    )
    x = np.linspace(-3.0, 3.0, 121)
    y = np.linspace(-3.0, 3.0, 121)
    xx, yy = np.meshgrid(x, y)

    mask = biconvex_mask(xx, yy, lens)

    assert mask.any()
    assert np.array_equal(mask, np.flip(mask, axis=0))
    assert np.array_equal(mask, np.flip(mask, axis=1))


def test_rasterize_epsilon_uses_air_and_lens_values_only():
    lens = LensConfig(
        lens_type="symmetric_biconvex",
        aperture_um=4.0,
        center_thickness_um=1.2,
        radius_of_curvature_um=4.0,
        lens_center_x_um=0.0,
        lens_center_y_um=0.0,
    )

    epsilon = rasterize_epsilon(
        domain_size_x_um=8.0,
        domain_size_y_um=6.0,
        resolution=10,
        lens=lens,
        epsilon_air=1.0,
        epsilon_lens=2.25,
    )

    assert epsilon.shape == (60, 80)
    assert set(np.unique(epsilon)).issubset({np.float32(1.0), np.float32(2.25)})
