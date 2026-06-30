from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skips when PyTorch is absent

from maxwell_train.physics import (  # noqa: E402
    build_clean_interior_mask,
    reconstruct_complex_fields,
    finite_difference_x,
    finite_difference_y,
    masked_maxwell_curl_residual,
    maxwell_curl_residual,
)
from maxwell_train.losses import (  # noqa: E402
    supervised_field_loss,
    combined_loss,
    loss_components,
)
from maxwell_train.standardization import FieldChannelStandardizer  # noqa: E402


# Grid + plane-wave conventions used across tests.
# A fine resolution (40 pts/lambda) keeps finite-difference truncation error
# well below the analytic-test tolerances, so an exact plane-wave solution
# yields a near-zero curl residual.
NY, NX = 80, 100
WAVELENGTH = 1.0
RESOLUTION = 40  # dx = dy = 1/resolution um; 40 points per wavelength
DX = 1.0 / RESOLUTION
OMEGA = 2.0 * math.pi / WAVELENGTH  # Meep normalized units: omega = 2*pi/lambda


def _grid():
    x = (torch.arange(NX, dtype=torch.float64) - (NX - 1) / 2.0) * DX
    y = (torch.arange(NY, dtype=torch.float64) - (NY - 1) / 2.0) * DX
    return x, y


def _analytic_plane_wave(incident_angle_deg: float, epsilon_air: float = 1.0):
    """A background-air plane wave that satisfies the TMz Maxwell curl equations.

    For a plane wave in a homogeneous medium with relative permittivity eps and
    non-magnetic mu=1, propagating along k = k0 (cos th, sin th), using the
    exp(-i omega t) convention:
        Ez = A exp(i (kx x + ky y))
        Hx =  (ky/omega) Ez        (Faraday: i omega Hx = dEz/dy)
        Hy = -(kx/omega) Ez        (Faraday: i omega Hy = -dEz/dx)
    with k0 = omega (since mu=1, eps=1 in air -> omega = k0). This is an exact
    solution, so the Maxwell curl residual must be ~0 (up to FD discretization).
    """
    theta = math.radians(incident_angle_deg)
    k0 = OMEGA  # eps=1, mu=1 -> |k| = omega
    kx = k0 * math.cos(theta)
    ky = k0 * math.sin(theta)
    x, y = _grid()
    X = x[None, :].expand(NY, NX)
    Y = y[:, None].expand(NY, NX)
    phase = kx * X + ky * Y
    Ez = torch.exp(1j * phase)
    Hx = (ky / OMEGA) * Ez
    Hy = -(kx / OMEGA) * Ez
    return Hx, Hy, Ez


def _stack_channels(Hx: torch.Tensor, Hy: torch.Tensor, Ez: torch.Tensor) -> torch.Tensor:
    """Stack complex fields into the HDF5 real/imag channel order."""
    return torch.stack(
        [Hx.real, Hx.imag, Hy.real, Hy.imag, Ez.real, Ez.imag], dim=0
    ).to(torch.float32)


def test_reconstruct_complex_fields_shape_and_values():
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)  # [1, 6, Ny, Nx]

    hx_c, hy_c, ez_c = reconstruct_complex_fields(fields)

    assert hx_c.shape == (1, NY, NX)
    assert hy_c.shape == (1, NY, NX)
    assert ez_c.shape == (1, NY, NX)
    assert hx_c.is_complex() and hy_c.is_complex() and ez_c.is_complex()
    torch.testing.assert_close(hx_c[0].real, Hx.real.to(torch.float32))
    torch.testing.assert_close(hx_c[0].imag, Hx.imag.to(torch.float32))


def test_finite_difference_x_shape_and_sign():
    # A field linear in x: f = 3*x -> df/dx = 3 everywhere interior.
    x, _ = _grid()
    f = 3.0 * x[None, :].expand(NY, NX).clone().to(torch.float64)
    dfdx = finite_difference_x(f, dx=DX)

    # Central differences shrink the boundary by one cell on each side.
    assert dfdx.shape == (NY, NX - 2)
    torch.testing.assert_close(dfdx, torch.full_like(dfdx, 3.0), rtol=0, atol=1e-6)


def test_finite_difference_y_shape_and_sign():
    _, y = _grid()
    f = (-2.0) * y[:, None].expand(NY, NX).clone().to(torch.float64)
    dfdy = finite_difference_y(f, dy=DX)

    assert dfdy.shape == (NY - 2, NX)
    torch.testing.assert_close(dfdy, torch.full_like(dfdy, -2.0), rtol=0, atol=1e-6)


def test_finite_difference_on_batched_complex_tensor():
    Hx, Hy, Ez = _analytic_plane_wave(30.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)  # [1,6,Ny,Nx]

    hx_c, _, _ = reconstruct_complex_fields(fields)
    # Derivatives must accept the batched complex tensor and shrink spatial axes.
    dfdx = finite_difference_x(hx_c, dx=DX)
    dfdy = finite_difference_y(hx_c, dy=DX)
    assert dfdx.shape == (1, NY, NX - 2)
    assert dfdy.shape == (1, NY - 2, NX)


def test_residual_near_zero_for_exact_plane_wave_normal():
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)  # air

    residual = maxwell_curl_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )

    assert residual.shape == (1,)  # per-batch scalar
    # Exact solution: residual limited only by finite-difference discretization.
    assert float(residual.abs().mean()) < 1e-2


def test_residual_near_zero_for_exact_plane_wave_oblique():
    Hx, Hy, Ez = _analytic_plane_wave(45.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    residual = maxwell_curl_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )

    assert float(residual.abs().mean()) < 2e-2


def test_residual_is_nonzero_for_unphysical_fields():
    rng = torch.Generator().manual_seed(0)
    fields = torch.randn((1, 6, NY, NX), dtype=torch.float32, generator=rng)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    residual = maxwell_curl_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )

    assert residual.shape == (1,)
    assert float(residual.abs().mean()) > 0.1


def test_residual_uses_epsilon_map_not_constant():
    # Same field, different epsilon maps -> different residual (eps enters Ampere).
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    eps_air = torch.ones((1, NY, NX), dtype=torch.float32)
    eps_lens = torch.full((1, NY, NX), 2.25, dtype=torch.float32)

    r_air = maxwell_curl_residual(
        fields, epsilon=eps_air, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )
    r_lens = maxwell_curl_residual(
        fields, epsilon=eps_lens, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )

    # The plane wave is only an exact solution in air; with eps=2.25 the residual
    # must differ (and be larger).
    assert float(r_air.abs().mean()) < 1e-2
    assert float(r_lens.abs().mean()) > float(r_air.abs().mean())


def test_residual_accepts_batch():
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0).repeat(3, 1, 1, 1)
    epsilon = torch.ones((3, NY, NX), dtype=torch.float32)

    residual = maxwell_curl_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )

    assert residual.shape == (3,)


def test_masked_residual_matches_full_domain_when_mask_is_all_true():
    Hx, Hy, Ez = _analytic_plane_wave(30.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    mask = torch.ones_like(epsilon, dtype=torch.bool)

    full = maxwell_curl_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )
    masked = masked_maxwell_curl_residual(
        fields,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        mask=mask,
    )

    torch.testing.assert_close(masked, full)


def test_clean_interior_mask_excludes_edges_source_plane_and_material_interfaces():
    epsilon = torch.ones((1, 12, 16), dtype=torch.float32)
    epsilon[:, 3:9, 8:13] = 2.25

    mask = build_clean_interior_mask(
        epsilon,
        resolution=10,
        source_position_x_um=-0.5,
        edge_exclusion_um=0.1,
        source_exclusion_um=0.1,
        interface_exclusion_um=0.1,
    )

    assert mask.shape == epsilon.shape
    assert mask.dtype == torch.bool
    assert not mask[:, 0, :].any()
    assert not mask[:, -1, :].any()
    assert not mask[:, :, 0].any()
    assert not mask[:, :, -1].any()

    x = (torch.arange(16, dtype=torch.float32) - (16 - 1) / 2.0) / 10.0
    source_column = int(torch.argmin(torch.abs(x - (-0.5))))
    assert not mask[0, :, source_column].any()

    # The material-interface band is excluded, while smooth interior points away
    # from all exclusions remain available for masked residual aggregation.
    assert not mask[0, 6, 8]
    assert not mask[0, 6, 12]
    assert mask[0, 10, 5]
    assert mask[0, 6, 10]


def test_clean_interior_mask_rejects_near_empty_masks():
    epsilon = torch.ones((1, 8, 10), dtype=torch.float32)

    with pytest.raises(ValueError, match="clean-interior mask"):
        build_clean_interior_mask(
            epsilon,
            resolution=10,
            source_position_x_um=0.0,
            edge_exclusion_um=0.4,
            source_exclusion_um=0.3,
            interface_exclusion_um=0.0,
            min_valid_fraction=0.2,
        )


def test_residual_accepts_raw_scale_after_inverse_standardization():
    # Standardize a raw plane-wave field, then inverse-transform and feed the
    # de-standardized values to the residual. It should still be ~0.
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)  # [1,6,Ny,Nx] raw torch

    # FieldChannelStandardizer is NumPy-based; fit on the NumPy view.
    fields_np = fields.detach().numpy()
    std = FieldChannelStandardizer.fit(fields_np)
    standardized_np = std.transform(fields_np)
    raw_recovered_np = std.inverse_transform(standardized_np)  # back to raw scale
    raw_recovered = torch.from_numpy(raw_recovered_np)

    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    residual = maxwell_curl_residual(
        raw_recovered, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    )
    assert float(residual.abs().mean()) < 1e-2


def test_supervised_field_loss_is_mse():
    pred = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)
    target = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)

    loss = supervised_field_loss(pred, target)
    assert float(loss) == pytest.approx(0.0, abs=1e-7)

    target_off = torch.tensor([[[[0.0, 0.0], [0.0, 0.0]]]], dtype=torch.float32)
    loss_off = supervised_field_loss(pred, target_off)
    # mean of (1^2+2^2+3^2+4^2)/4 = 30/4
    assert float(loss_off) == pytest.approx(7.5, abs=1e-6)


def test_supervised_field_loss_shape_contract():
    pred = torch.randn((2, 6, NY, NX), dtype=torch.float32)
    target = torch.randn((2, 6, NY, NX), dtype=torch.float32)
    loss = supervised_field_loss(pred, target)
    assert loss.shape == ()
    assert loss.dtype == torch.float32


def test_lambda_physics_zero_equals_supervised_loss():
    torch.manual_seed(0)
    pred = torch.randn((2, 6, NY, NX), dtype=torch.float32)
    target = torch.randn((2, 6, NY, NX), dtype=torch.float32)
    epsilon = torch.ones((2, NY, NX), dtype=torch.float32)

    pure_supervised = supervised_field_loss(pred, target)

    combined = combined_loss(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        lambda_data=1.0,
        lambda_physics=0.0,
    )

    torch.testing.assert_close(combined, pure_supervised, rtol=0, atol=1e-6)


def test_lambda_physics_zero_skips_physics(monkeypatch):
    # When lambda_physics == 0, the expensive physics path must not be invoked.
    import maxwell_train.losses as losses_module

    called = {"count": 0}
    original = losses_module.maxwell_curl_residual

    def spy(*args, **kwargs):
        called["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(losses_module, "maxwell_curl_residual", spy)

    pred = torch.randn((1, 6, NY, NX), dtype=torch.float32)
    target = torch.randn((1, 6, NY, NX), dtype=torch.float32)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    combined_loss(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        lambda_data=2.0,
        lambda_physics=0.0,
    )
    assert called["count"] == 0


def test_combined_loss_weights_components():
    torch.manual_seed(1)
    pred = torch.randn((1, 6, NY, NX), dtype=torch.float32)
    target = torch.randn((1, 6, NY, NX), dtype=torch.float32)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    ld, lp = 3.0, 0.5
    combined = combined_loss(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        lambda_data=ld,
        lambda_physics=lp,
    )
    expected = ld * supervised_field_loss(pred, target) + lp * maxwell_curl_residual(
        pred, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    ).mean()
    torch.testing.assert_close(combined, expected, rtol=1e-5, atol=1e-6)


def test_masked_curl_loss_uses_clean_interior_mask(monkeypatch):
    import maxwell_train.losses as losses_module

    calls = {"full": 0, "masked": 0}

    def full_spy(*_args, **_kwargs):
        calls["full"] += 1
        return torch.tensor([100.0], dtype=torch.float32)

    def masked_spy(*_args, **_kwargs):
        calls["masked"] += 1
        return torch.tensor([3.0], dtype=torch.float32)

    monkeypatch.setattr(losses_module, "maxwell_curl_residual", full_spy)
    monkeypatch.setattr(losses_module, "masked_maxwell_curl_residual", masked_spy)

    pred = torch.zeros((1, 6, NY, NX), dtype=torch.float32)
    target = torch.zeros_like(pred)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    mask = torch.ones((1, NY, NX), dtype=torch.bool)

    total, data, physics = loss_components(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        lambda_data=2.0,
        lambda_physics=0.5,
        physics_loss="masked_curl",
        clean_interior_mask=mask,
    )

    assert calls == {"full": 0, "masked": 1}
    assert float(data) == pytest.approx(0.0)
    assert float(physics) == pytest.approx(3.0)
    assert float(total) == pytest.approx(1.5)


def test_masked_curl_loss_requires_clean_interior_mask():
    pred = torch.zeros((1, 6, NY, NX), dtype=torch.float32)
    target = torch.zeros_like(pred)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    with pytest.raises(ValueError, match="clean_interior_mask"):
        loss_components(
            pred,
            target,
            epsilon=epsilon,
            wavelength_um=WAVELENGTH,
            resolution=RESOLUTION,
            lambda_data=1.0,
            lambda_physics=1.0,
            physics_loss="masked_curl",
        )


def test_combined_loss_physics_path_gradient_flows():
    torch.manual_seed(2)
    pred = torch.randn((1, 6, NY, NX), dtype=torch.float32, requires_grad=True)
    target = torch.randn((1, 6, NY, NX), dtype=torch.float32)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    loss = combined_loss(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=WAVELENGTH,
        resolution=RESOLUTION,
        lambda_data=1.0,
        lambda_physics=1.0,
    )
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_physics_and_losses_modules_do_not_import_meep_backend():
    """ADR-0005: physics + losses must not import the Meep backend."""
    import ast

    for module_name in ("maxwell_train.physics", "maxwell_train.losses"):
        module = __import__(module_name, fromlist=["x"])
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        meep_imports = [name for name in imports if "meep" in name.lower()]
        assert not meep_imports, f"{module_name} imports meep backend: {meep_imports}"
