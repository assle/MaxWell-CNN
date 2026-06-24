import numpy as np
import pytest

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


def test_biconvex_mask_tapers_thinner_at_aperture_edge_than_on_axis():
    # The symmetry and values-only tests above would ALSO pass for a centered
    # rectangular slab: a slab is symmetric about both axes and uses only
    # {epsilon_air, epsilon_lens}. The plan's original buggy biconvex_mask
    # produced exactly such a slab (the |x| <= half_thickness clip dominated the
    # misplaced surface vertices). A genuine biconvex lens must TAPER -- thicker
    # on the optical axis than at the aperture edge -- so this test rejects a
    # slab regression by checking that the edge half-width is strictly (and
    # substantially) smaller than the on-axis half-width.
    lens = LensConfig(
        lens_type="symmetric_biconvex",
        aperture_um=4.0,
        center_thickness_um=1.2,
        radius_of_curvature_um=4.0,
        lens_center_x_um=0.0,
        lens_center_y_um=0.0,
    )
    # Fine grid (0.01 um spacing) so the on-axis and aperture-edge rows are
    # well-resolved; linspace hits y=0.0 and y=2.0 exactly.
    coord = np.linspace(-3.0, 3.0, 601)
    xx, yy = np.meshgrid(coord, coord)
    mask = biconvex_mask(xx, yy, lens)

    def half_width_at(y_target: float) -> float:
        row = int(np.argmin(np.abs(coord - y_target)))
        xs = coord[mask[row]]
        assert xs.size > 0, f"biconvex mask is empty at y={y_target} (row {row})"
        return float(xs.max() - xs.min()) / 2.0

    # On the optical axis the lens spans the full center thickness, so the
    # half-width equals center_thickness / 2 (= 0.6). A slab would also satisfy
    # this; it is the edge comparison below that distinguishes the two.
    on_axis_half_width = half_width_at(0.0)
    assert on_axis_half_width == pytest.approx(lens.center_thickness_um / 2.0, abs=0.02)

    # At the aperture edge the lens should be much thinner. For these params the
    # expected edge half-width is center_thickness/2 - sag ~= 0.06 um, so the
    # drop from on-axis (0.6) is ~0.54 um. A slab keeps edge == on-axis (0.6),
    # failing the strict < comparison below by a wide margin.
    edge_half_width = half_width_at(lens.aperture_um / 2.0)
    assert edge_half_width < on_axis_half_width - 0.5
