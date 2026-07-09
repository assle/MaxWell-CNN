"""散射场目标的标定、拆分与重构（ADR-0015）单测。

验证 beta 标定能从 ``total = beta*prior + scattering`` 中精确恢复入射波、干净拆出
散射场，且重构总场与拆分互逆。纯 NumPy，不依赖 PyTorch 或 Meep。
"""
from __future__ import annotations

import math

import numpy as np

from maxwell_train.target import (
    calibrated_incident_fields,
    calibrated_incident_for_row,
    fit_incident_calibration,
    reconstruct_total_fields,
    scattered_fields,
)


def _plane_wave_prior(ny: int, nx: int, theta_deg: float, wavelength: float = 1.0) -> np.ndarray:
    """解析单位振幅入射平面波先验 [6, Ny, Nx]（与 incident_field_prior 同约定）。"""
    theta = math.radians(theta_deg)
    k0 = 2.0 * math.pi / wavelength
    x = (np.arange(nx, dtype=np.float32) - (nx - 1) / 2.0) * 0.1
    y = (np.arange(ny, dtype=np.float32) - (ny - 1) / 2.0) * 0.1
    phase = k0 * (math.cos(theta) * x[None, :] + math.sin(theta) * y[:, None])
    ez = np.exp(1j * phase).astype(np.complex64)
    hx = math.sin(theta) * ez
    hy = -math.cos(theta) * ez
    return np.stack(
        [hx.real, hx.imag, hy.real, hy.imag, ez.real, ez.imag], axis=0
    ).astype(np.float32)


def test_fit_recovers_beta_for_pure_incident():
    prior = _plane_wave_prior(20, 24, 30.0)
    beta_true = 0.3 - 0.7j
    total = calibrated_incident_fields(prior, beta_true)  # pure incident, no scattering

    beta = fit_incident_calibration(prior, total)

    assert abs(beta - beta_true) < 1e-4


def test_fit_recovers_beta_with_small_scattering_perturbation():
    rng = np.random.default_rng(0)
    prior = _plane_wave_prior(40, 48, 45.0)
    beta_true = 0.25 + 0.4j
    incident = calibrated_incident_fields(prior, beta_true)
    # 透镜散射是入射波的小扰动。
    scattering = (rng.standard_normal(prior.shape).astype(np.float32) * 0.05)
    total = incident + scattering

    beta = fit_incident_calibration(prior, total)

    assert abs(beta - beta_true) < 3e-3


def test_scattered_is_total_minus_calibrated_incident():
    rng = np.random.default_rng(1)
    prior = _plane_wave_prior(16, 20, 0.0)
    beta = 0.4 + 0.2j
    incident = calibrated_incident_fields(prior, beta)
    scattering = rng.standard_normal(prior.shape).astype(np.float32) * 0.1
    total = incident + scattering

    scattered = scattered_fields(total, incident)

    np.testing.assert_allclose(scattered, scattering, atol=1e-5)


def test_reconstruct_total_is_exact_inverse_of_scattered():
    rng = np.random.default_rng(2)
    prior = _plane_wave_prior(24, 28, 60.0)
    beta = 0.2 - 0.5j
    incident = calibrated_incident_fields(prior, beta)
    total = incident + rng.standard_normal(prior.shape).astype(np.float32) * 0.2

    scattered = scattered_fields(total, incident)
    reconstructed = reconstruct_total_fields(scattered, incident)

    np.testing.assert_allclose(reconstructed, total, atol=1e-6)


def test_calibrated_incident_fields_scales_all_three_components_equally():
    prior = _plane_wave_prior(12, 16, 30.0)
    beta = 0.5 + 0.5j
    cal = calibrated_incident_fields(prior, beta)

    # 三分量（hx, hy, ez）应共享同一复 beta。
    for c in range(0, 6, 2):
        p_c = prior[c] + 1j * prior[c + 1]
        cal_c = cal[c] + 1j * cal[c + 1]
        np.testing.assert_allclose(cal_c, beta * p_c, atol=1e-5)


def test_naive_beta_one_leaves_large_residual_but_calibration_removes_it():
    """证明 PRD 字面 beta=1 有害、beta 标定必要（user story 4 的依据）。"""
    prior = _plane_wave_prior(40, 48, 30.0)
    beta_true = 0.25 + 0.4j  # FDTD 入射幅度远小于 1 且有相位偏移
    incident = calibrated_incident_fields(prior, beta_true)
    scattering = np.zeros_like(prior)  # 无透镜散射，total 就是纯入射
    total = incident + scattering

    naive = scattered_fields(total, prior)  # beta=1（解析单位先验）
    beta = fit_incident_calibration(prior, total)
    calibrated = scattered_fields(total, calibrated_incident_fields(prior, beta))

    # 纯入射下：标定散射应趋近 0，朴素散射约为 (beta-1)*prior 远不为 0。
    assert np.linalg.norm(calibrated) < 1e-4
    assert np.linalg.norm(naive) > 0.5 * np.linalg.norm(total)


def _fake_row(total_fields: np.ndarray, *, angle_deg: float = 30.0, wavelength_um: float = 1.0):
    from maxwell_train.dataset import DatasetRow

    ny, nx = total_fields.shape[1], total_fields.shape[2]
    epsilon = np.ones((ny, nx), dtype=np.float32)
    return DatasetRow(
        case_id=0,
        epsilon=epsilon,
        fields=total_fields.astype(np.float32),
        wavelength_um=wavelength_um,
        incident_angle_deg=angle_deg,
        params={
            "lens_params": {"aperture_um": 4.0},
            "simulation_params": {
                "domain_size_x_um": 12.0,
                "domain_size_y_um": 8.0,
                "resolution": 10,
                "pml_thickness_um": 1.0,
                "source_position_x_um": -4.5,
                "source_position_y_um": 0.0,
                "monitor_type": "full_domain",
            },
            "material_params": {"epsilon_air": 1.0, "epsilon_lens": 2.25},
        },
    )


def test_calibrated_incident_for_row_matches_array_path():
    """``calibrated_incident_for_row`` 与数组路径一致（端到端单 case 入口）。"""
    from maxwell_train.input_channels import incident_field_prior_fields

    prior = _plane_wave_prior(61, 81, 30.0, wavelength=1.0)
    beta_true = 0.3 - 0.2j
    total = calibrated_incident_fields(prior, beta_true)
    row = _fake_row(total, angle_deg=30.0, wavelength_um=1.0)

    cal_row = calibrated_incident_for_row(row)

    prior_row = incident_field_prior_fields(row)
    beta_row = fit_incident_calibration(prior_row, row.fields)
    cal_array = calibrated_incident_fields(prior_row, beta_row)
    np.testing.assert_allclose(cal_row, cal_array, atol=1e-5)
    # 散射场重构总场互逆。
    np.testing.assert_allclose(
        reconstruct_total_fields(scattered_fields(row.fields, cal_row), cal_row),
        row.fields,
        atol=1e-5,
    )


def test_target_module_does_not_import_meep_backend():
    """ADR-0005：散射场目标模块不得 import Meep 后端。"""
    import ast
    from pathlib import Path

    import maxwell_train.target as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"target imports meep backend: {meep_imports}"
