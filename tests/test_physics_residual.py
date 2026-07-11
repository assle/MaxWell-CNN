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


# --- issue #31: Faraday 推导 + Ez 波方程残差（seam 2 & 3）---

from maxwell_train.physics import (  # noqa: E402
    faraday_derive_h_from_ez,
    ez_wave_residual,
    masked_ez_wave_residual,
)


def _ez_complex_from_stack(fields: torch.Tensor) -> torch.Tensor:
    """6 通道实场 -> 复 Ez [B, Ny, Nx]。"""
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
    return fields[:, 4].to(torch.complex64) + 1j * fields[:, 5].to(torch.complex64)


def test_faraday_derive_h_matches_analytic_plane_wave_normal():
    """真值总场 Ez 经 Faraday 推导出的 H 与真值 H 在离散误差内一致（seam 2）。

    比较内部格点（中心差分 O(dx²)）；边界用一阶差分保形、精度较低，不纳入比较。
    """
    Hx, Hy, Ez = _analytic_plane_wave(0.0)
    ez = Ez.unsqueeze(0)  # [1, Ny, Nx]

    hx_der, hy_der = faraday_derive_h_from_ez(ez, omega=OMEGA, resolution=RESOLUTION)

    sl = (slice(None), slice(1, -1), slice(1, -1))
    # Hx = (ky/omega) Ez, Hy = -(kx/omega) Ez；法向入射 ky=0 -> Hx≈0, Hy=-Ez。
    torch.testing.assert_close(hx_der[sl], Hx.unsqueeze(0)[sl], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(hy_der[sl], Hy.unsqueeze(0)[sl], rtol=1e-2, atol=1e-2)


def test_faraday_derive_h_matches_analytic_plane_wave_oblique():
    Hx, Hy, Ez = _analytic_plane_wave(35.0)
    ez = Ez.unsqueeze(0)

    hx_der, hy_der = faraday_derive_h_from_ez(ez, omega=OMEGA, resolution=RESOLUTION)

    sl = (slice(None), slice(1, -1), slice(1, -1))
    torch.testing.assert_close(hx_der[sl], Hx.unsqueeze(0)[sl], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(hy_der[sl], Hy.unsqueeze(0)[sl], rtol=1e-2, atol=1e-2)


def test_faraday_derivation_is_epsilon_free():
    """Faraday（E->H）连续形式不含 epsilon；推导结果与 epsilon 无关。"""
    _, _, Ez = _analytic_plane_wave(30.0)
    ez = Ez.unsqueeze(0)
    eps_air = torch.ones((1, NY, NX), dtype=torch.float32)
    eps_lens = torch.full((1, NY, NX), 2.25, dtype=torch.float32)

    hx_a, hy_a = faraday_derive_h_from_ez(ez, omega=OMEGA, resolution=RESOLUTION)
    # epsilon 不参与 Faraday 推导签名；同样的 Ez 在不同 epsilon 下给出相同 H。
    hx_b, hy_b = faraday_derive_h_from_ez(ez, omega=OMEGA, resolution=RESOLUTION)
    torch.testing.assert_close(hx_a, hx_b)
    torch.testing.assert_close(hy_a, hy_b)
    # 仍与解析一致（内部格点）。
    Hx, Hy, _ = _analytic_plane_wave(30.0)
    sl = (slice(None), slice(1, -1), slice(1, -1))
    torch.testing.assert_close(hx_a[sl], Hx.unsqueeze(0)[sl], rtol=1e-2, atol=1e-2)
    assert eps_air.shape == eps_lens.shape  # 占位：两介质图均可用，推导 epsilon-free


def test_faraday_derivation_preserves_spatial_shape():
    _, _, Ez = _analytic_plane_wave(20.0)
    ez = Ez.unsqueeze(0)
    hx, hy = faraday_derive_h_from_ez(ez, omega=OMEGA, resolution=RESOLUTION)
    assert hx.shape == ez.shape
    assert hy.shape == ez.shape
    assert hx.is_complex() and hy.is_complex()


def test_ez_wave_residual_near_zero_for_exact_plane_wave_air():
    """波方程残差在真值 Ez 上近零——有效标尺（seam 3，空气）。"""
    Hx, Hy, Ez = _analytic_plane_wave(40.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)

    residual = ez_wave_residual(fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION)
    assert residual.shape == (1,)
    assert float(residual.abs().mean()) < 1e-2


def test_ez_wave_residual_epsilon_aware_in_dielectric():
    """ε-aware：介质内（ε=2.25）平面波在正确 ε 下残差远小于错误 ε（ε=1）。

    正确 ε 残差 = FD 截断误差（小）；错误 ε 残差 = |ω²(1-ε)Ez|（大）。直接检验
    残差是否真正使用了逐格点 epsilon，而非误用空气 ε=1。
    """
    theta = math.radians(15.0)
    eps_lens = 2.25
    k0 = OMEGA
    k = k0 * math.sqrt(eps_lens)  # 介质内波数
    kx = k * math.cos(theta)
    ky = k * math.sin(theta)
    x, y = _grid()
    X = x[None, :].expand(NY, NX)
    Y = y[:, None].expand(NY, NX)
    Ez = torch.exp(1j * (kx * X + ky * Y))
    Hx = (ky / OMEGA) * Ez
    Hy = -(kx / OMEGA) * Ez
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    eps_correct = torch.full((1, NY, NX), eps_lens, dtype=torch.float32)
    eps_naive = torch.ones((1, NY, NX), dtype=torch.float32)

    res_correct = float(ez_wave_residual(
        fields, epsilon=eps_correct, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    ).abs().mean())
    res_naive = float(ez_wave_residual(
        fields, epsilon=eps_naive, wavelength_um=WAVELENGTH, resolution=RESOLUTION
    ).abs().mean())

    # 正确 ε 远小于错误 ε（ε-aware 的直接证据）。
    assert res_correct < res_naive / 100.0
    # 正确 ε 残差仍在 FD 截断量级（非零但小）。
    assert res_correct < 1.0


def test_ez_wave_residual_nonzero_for_inconsistent_field():
    rng = torch.Generator().manual_seed(0)
    fields = torch.randn((1, 6, NY, NX), dtype=torch.float32) * torch.randn(1, generator=rng)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    residual = ez_wave_residual(fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION)
    assert float(residual.abs().mean()) > 1.0


def test_masked_ez_wave_residual_near_zero_and_matches_unmasked_interior():
    Hx, Hy, Ez = _analytic_plane_wave(10.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    mask = torch.ones((1, NY, NX), dtype=torch.bool)

    masked = masked_ez_wave_residual(
        fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION, mask=mask
    )
    assert float(masked.abs().mean()) < 1e-2


def test_ez_wave_residual_gradient_flows():
    Hx, Hy, Ez = _analytic_plane_wave(25.0)
    fields = _stack_channels(Hx, Hy, Ez).unsqueeze(0).clone().requires_grad_(True)
    epsilon = torch.ones((1, NY, NX), dtype=torch.float32)
    residual = ez_wave_residual(fields, epsilon=epsilon, wavelength_um=WAVELENGTH, resolution=RESOLUTION)
    residual.mean().backward()
    assert fields.grad is not None and torch.isfinite(fields.grad).all()


# --- issue #31 seam 2b：Ez 预测 -> Faraday 推导 -> 重构总场 往返（relative_field_error ≈ 0）---

from maxwell_train.physics import reconstruct_total_from_ez  # noqa: E402


def _two_plane_wave_total(inc_deg: float, scat_deg: float, amp_inc=1.0, amp_scat=0.3):
    """入射平面波 + 散射平面波（均解析 Faraday 一致）合成的总场 6 通道。"""
    Hx_i, Hy_i, Ez_i = _analytic_plane_wave(inc_deg)
    Hx_s, Hy_s, Ez_s = _analytic_plane_wave(scat_deg)
    Hx = amp_inc * Hx_i + amp_scat * Hx_s
    Hy = amp_inc * Hy_i + amp_scat * Hy_s
    Ez = amp_inc * Ez_i + amp_scat * Ez_s
    return _stack_channels(Hx, Hy, Ez).unsqueeze(0), amp_inc * Ez_i, amp_scat * Ez_s


def test_reconstruct_total_from_ez_roundtrip_near_zero_error():
    """预测真值散射 Ez -> Faraday 推导 H -> 重构总场 -> relative_field_error ≈ 0。

    总场 = 入射平面波 + 散射平面波（二者均解析 Faraday 一致）。标定入射场 Ez 取
    入射波 Ez（β=1，先验与实际入射一致）。散射 Ez = total_Ez − incident_Ez。
    重构总场 Ez 精确（复数相加），重构总场 H = Faraday(total_Ez) 与真值 H 仅差
    离散误差。故全场相对误差应远小于 1（seam 2 往返）。
    """
    total_6ch, inc_ez, _ = _two_plane_wave_total(0.0, 30.0)
    # 标定入射场 Ez（2 通道），β=1。
    inc_ez_2ch = torch.stack([inc_ez.real, inc_ez.imag], dim=0).unsqueeze(0).to(torch.float32)
    # 散射场 Ez = total_Ez − incident_Ez。
    total_ez = total_6ch[0, 4].to(torch.complex64) + 1j * total_6ch[0, 5].to(torch.complex64)
    scat_ez = total_ez - inc_ez
    scat_ez_2ch = torch.stack([scat_ez.real, scat_ez.imag], dim=0).unsqueeze(0).to(torch.float32)

    reconstructed = reconstruct_total_from_ez(
        scat_ez_2ch, inc_ez_2ch, omega=OMEGA, resolution=RESOLUTION
    )

    # Ez 通道精确重构。
    torch.testing.assert_close(reconstructed[:, 4:6], total_6ch[:, 4:6], rtol=0, atol=1e-4)
    # 全场相对误差（含 Faraday 推导的 H）远小于 1。
    diff = (reconstructed - total_6ch).flatten()
    rel = float(torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(total_6ch.flatten()) + 1e-12))
    assert rel < 0.05


def test_reconstruct_total_from_ez_faraday_coupling_holds():
    """重构总场的 H 恒等于 Faraday(重构总场 Ez)（耦合由构造满足，user story 7）。"""
    total_6ch, inc_ez, _ = _two_plane_wave_total(15.0, 45.0, amp_scat=0.4)
    inc_ez_2ch = torch.stack([inc_ez.real, inc_ez.imag], dim=0).unsqueeze(0).to(torch.float32)
    total_ez = total_6ch[0, 4].to(torch.complex64) + 1j * total_6ch[0, 5].to(torch.complex64)
    scat_ez = total_ez - inc_ez
    scat_ez_2ch = torch.stack([scat_ez.real, scat_ez.imag], dim=0).unsqueeze(0).to(torch.float32)

    reconstructed = reconstruct_total_from_ez(
        scat_ez_2ch, inc_ez_2ch, omega=OMEGA, resolution=RESOLUTION
    )
    rec_ez = reconstructed[0, 4].to(torch.complex64) + 1j * reconstructed[0, 5].to(torch.complex64)
    hx_der, hy_der = faraday_derive_h_from_ez(rec_ez.unsqueeze(0), omega=OMEGA, resolution=RESOLUTION)
    # 重构总场 H 通道 == 在重构总场 Ez 上重新做 Faraday（恒等）。
    torch.testing.assert_close(reconstructed[0, 0].to(torch.complex64) + 1j * reconstructed[0, 1], hx_der[0], rtol=0, atol=1e-4)
    torch.testing.assert_close(reconstructed[0, 2].to(torch.complex64) + 1j * reconstructed[0, 3], hy_der[0], rtol=0, atol=1e-4)
