from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from maxwell_train.dataset import DatasetRow
from maxwell_train.input_channels import (
    SUPPORTED_INPUT_CHANNELS,
    build_input_channels,
    incident_field_prior,
    incident_ez_prior,
    monitor_grid,
)


def _make_row(
    *,
    ny: int = 6,
    nx: int = 8,
    wavelength_um: float = 1.55,
    incident_angle_deg: float = 0.0,
    epsilon_lens: float = 2.25,
    resolution: int = 10,
    domain_size_x_um: float = 12.0,
    domain_size_y_um: float = 8.0,
    pml_thickness_um: float = 1.0,
    source_position_x_um: float = -4.5,
) -> DatasetRow:
    epsilon = np.ones((ny, nx), dtype=np.float32)  # all-air for prior tests
    fields = np.zeros((6, ny, nx), dtype=np.float32)
    return DatasetRow(
        case_id=0,
        epsilon=epsilon,
        fields=fields,
        wavelength_um=wavelength_um,
        incident_angle_deg=incident_angle_deg,
        params={
            "lens_params": {"aperture_um": 4.0},
            "simulation_params": {
                "domain_size_x_um": domain_size_x_um,
                "domain_size_y_um": domain_size_y_um,
                "resolution": resolution,
                "pml_thickness_um": pml_thickness_um,
                "source_position_x_um": source_position_x_um,
                "source_position_y_um": 0.0,
                "monitor_type": "full_domain",
            },
            "material_params": {"epsilon_air": 1.0, "epsilon_lens": epsilon_lens},
        },
    )


def test_supported_input_channels_vocabulary():
    assert SUPPORTED_INPUT_CHANNELS == {
        "epsilon",
        "wavelength",
        "sin_incident_angle",
        "cos_incident_angle",
        "incident_ez_real",
        "incident_ez_imag",
        "incident_hx_real",
        "incident_hx_imag",
        "incident_hy_real",
        "incident_hy_imag",
    }


def test_build_input_channels_shape_and_order():
    row = _make_row()
    channels = [
        "epsilon",
        "wavelength",
        "sin_incident_angle",
        "cos_incident_angle",
        "incident_ez_real",
        "incident_ez_imag",
        "incident_hx_real",
        "incident_hx_imag",
        "incident_hy_real",
        "incident_hy_imag",
    ]

    tensor = build_input_channels(row, channels=channels)

    assert tensor.shape == (10, 6, 8)
    assert tensor.dtype == np.float32


def test_epsilon_channel_copies_raw_map():
    row = _make_row()
    row = row.__class__(
        case_id=row.case_id,
        epsilon=np.full((6, 8), 2.5, dtype=np.float32),
        fields=row.fields,
        wavelength_um=row.wavelength_um,
        incident_angle_deg=row.incident_angle_deg,
        params=row.params,
    )

    tensor = build_input_channels(row, channels=["epsilon"])

    np.testing.assert_array_equal(tensor[0], np.full((6, 8), 2.5, dtype=np.float32))


def test_wavelength_channel_is_constant_map():
    row = _make_row(wavelength_um=1.25)

    tensor = build_input_channels(row, channels=["wavelength"])

    assert tensor.shape == (1, 6, 8)
    np.testing.assert_allclose(tensor[0], np.full((6, 8), 1.25, dtype=np.float32))


def test_sin_and_cos_incident_angle_channels_are_constant_maps():
    row = _make_row(incident_angle_deg=30.0)

    tensor = build_input_channels(row, channels=["sin_incident_angle", "cos_incident_angle"])

    expected_sin = math.sin(math.radians(30.0))
    expected_cos = math.cos(math.radians(30.0))
    np.testing.assert_allclose(tensor[0], np.full((6, 8), expected_sin, dtype=np.float32))
    np.testing.assert_allclose(tensor[1], np.full((6, 8), expected_cos, dtype=np.float32))


def test_monitor_grid_aligned_to_non_pml_full_domain():
    # full_domain monitor = non-PML box centered at the origin. A 12x8 um cell
    # with 1 um PML and resolution 10 gives a 10x6 um non-PML span, sampled at
    # dx = dy = 0.1 um -> Nx=101, Ny=61 when centered about the origin.
    row = _make_row(
        ny=61,
        nx=101,
        resolution=10,
        domain_size_x_um=12.0,
        domain_size_y_um=8.0,
        pml_thickness_um=1.0,
    )

    x_um, y_um = monitor_grid(row)

    assert x_um.shape == (101,)
    assert y_um.shape == (61,)
    # Meep resolution spacing.
    assert float(x_um[1] - x_um[0]) == pytest.approx(0.1)
    assert float(y_um[1] - y_um[0]) == pytest.approx(0.1)
    # Grid is symmetric about the origin (domain-centered coordinates).
    assert float(x_um[0]) == pytest.approx(-5.0, abs=0.05)
    assert float(x_um[-1]) == pytest.approx(5.0, abs=0.05)
    assert float(y_um[0]) == pytest.approx(-3.0, abs=0.05)
    assert float(y_um[-1]) == pytest.approx(3.0, abs=0.05)
    assert float(x_um[(len(x_um) - 1) // 2]) == pytest.approx(0.0, abs=1e-6)


def test_incident_ez_prior_normal_incidence_is_propagating_plane_wave():
    # Angle 0: Ez = exp(i k0 (x - x_src)) with k0 = 2*pi/lambda in air.
    # Grid chosen so the source plane (x=-4.5) falls inside the exported region.
    row = _make_row(
        ny=61,
        nx=101,
        wavelength_um=1.0,
        incident_angle_deg=0.0,
        resolution=10,
        domain_size_x_um=12.0,
        domain_size_y_um=8.0,
        pml_thickness_um=1.0,
        source_position_x_um=-4.5,
    )

    real_map, imag_map = incident_ez_prior(row)

    assert real_map.shape == (61, 101)
    assert real_map.dtype == np.float32

    x_um, _ = monitor_grid(row)
    k0 = 2.0 * math.pi / 1.0
    expected = np.exp(1j * k0 * (x_um - (-4.5))).astype(np.complex64)
    expected = np.broadcast_to(expected[np.newaxis, :], real_map.shape)

    np.testing.assert_allclose(real_map, expected.real, atol=1e-5)
    np.testing.assert_allclose(imag_map, expected.imag, atol=1e-5)

    # At the source plane the incident Ez has zero phase (real = 1, imag = 0).
    src_col = int(np.argmin(np.abs(x_um - (-4.5))))
    np.testing.assert_allclose(real_map[:, src_col], 1.0, atol=1e-5)
    np.testing.assert_allclose(imag_map[:, src_col], 0.0, atol=1e-5)


def test_incident_ez_prior_nonzero_angle_uses_full_wavevector():
    # theta from +x toward +y: k = k0 (cos theta, sin theta).
    row = _make_row(
        ny=61,
        nx=101,
        wavelength_um=1.0,
        incident_angle_deg=30.0,
        resolution=10,
        domain_size_x_um=12.0,
        domain_size_y_um=8.0,
        pml_thickness_um=1.0,
        source_position_x_um=-4.5,
    )

    real_map, imag_map = incident_ez_prior(row)

    x_um, y_um = monitor_grid(row)
    theta = math.radians(30.0)
    k0 = 2.0 * math.pi / 1.0
    phase = k0 * (math.cos(theta) * (x_um[None, :] - (-4.5)) + math.sin(theta) * y_um[:, None])
    expected = np.exp(1j * phase).astype(np.complex64)

    np.testing.assert_allclose(real_map, expected.real, atol=1e-5)
    np.testing.assert_allclose(imag_map, expected.imag, atol=1e-5)


def test_incident_ez_channels_match_prior():
    row = _make_row(
        ny=20,
        nx=30,
        wavelength_um=1.0,
        incident_angle_deg=30.0,
        resolution=10,
        source_position_x_um=-4.5,
    )

    tensor = build_input_channels(row, channels=["incident_ez_real", "incident_ez_imag"])
    real_map, imag_map = incident_ez_prior(row)

    np.testing.assert_allclose(tensor[0], real_map, atol=1e-6)
    np.testing.assert_allclose(tensor[1], imag_map, atol=1e-6)


def test_incident_field_prior_derives_h_from_ez_for_tmz_plane_wave():
    row = _make_row(
        ny=20,
        nx=30,
        wavelength_um=1.0,
        incident_angle_deg=30.0,
        resolution=10,
        source_position_x_um=-4.5,
    )

    priors = incident_field_prior(row)
    ez = priors["incident_ez_real"] + 1j * priors["incident_ez_imag"]
    hx = priors["incident_hx_real"] + 1j * priors["incident_hx_imag"]
    hy = priors["incident_hy_real"] + 1j * priors["incident_hy_imag"]

    theta = math.radians(30.0)
    np.testing.assert_allclose(hx, math.sin(theta) * ez, atol=1e-6)
    np.testing.assert_allclose(hy, -math.cos(theta) * ez, atol=1e-6)


def test_incident_h_channels_match_prior():
    row = _make_row(
        ny=20,
        nx=30,
        wavelength_um=1.0,
        incident_angle_deg=45.0,
        resolution=10,
        source_position_x_um=-4.5,
    )

    channels = [
        "incident_hx_real",
        "incident_hx_imag",
        "incident_hy_real",
        "incident_hy_imag",
    ]
    tensor = build_input_channels(row, channels=channels)
    priors = incident_field_prior(row)

    for index, channel in enumerate(channels):
        np.testing.assert_allclose(tensor[index], priors[channel], atol=1e-6)


def test_build_input_channels_rejects_unsupported_channel():
    row = _make_row()

    with pytest.raises(ValueError, match="unsupported input channel"):
        build_input_channels(row, channels=["epsilon", "bogus"])


def test_input_channels_module_does_not_import_meep_backend():
    """ADR-0005: training-side input construction must not import the Meep backend."""
    import ast

    import maxwell_train.input_channels as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"input_channels imports meep backend: {meep_imports}"
