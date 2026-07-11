"""Evaluator 的直接单测：物理上下文收敛、去标准化、损失、掩膜、评估行（架构 #1，Shape A）。

不经 HDF5 / CLI，直接构造 config + standardizer + 张量，验证 Evaluator 把
wavelength / resolution / lambda / physics_loss 等上下文收敛到一处后，各评估
入口的形状、键、可微性与掩膜行为。
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # 无 PyTorch 时跳过本文件
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from maxwell_train.checkpoint import save_checkpoint  # noqa: E402
from maxwell_train.config import (  # noqa: E402
    DatasetConfig,
    InputsConfig,
    LossConfig,
    MaskedPhysicsResidualConfig,
    MaskedPhysicsResidualMetricsConfig,
    MetricsConfig,
    ModelConfig,
    OutputsConfig,
    SplitConfig,
    TrainConfig,
    TrainingConfig,
)
from maxwell_train.evaluation import Evaluator  # noqa: E402
from maxwell_train.physics import reconstruct_total_from_ez  # noqa: E402
from maxwell_train.models.unet import UNet  # noqa: E402
from maxwell_train.standardization import FieldChannelStandardizer  # noqa: E402

NY, NX = 12, 16  # 需被 2^depth=4 整除，U-Net 才能下采样


def _tiny_config(
    tmp_path,
    *,
    lambda_physics: float = 0.0,
    physics_loss: str = "none",
    masked_metrics_enabled: bool = False,
    prediction_target: str = "total",
    out_channels: int | None = None,
) -> TrainConfig:
    if out_channels is None:
        out_channels = 2 if prediction_target == "scattered_ez" else 6
    return TrainConfig(
        dataset=DatasetConfig(path=str(tmp_path / "data.h5")),
        split=SplitConfig(
            strategy="parameter_held_out",
            test_incident_angle_min_deg=60.0,
            validation_fraction=0.25,
            seed=42,
        ),
        inputs=InputsConfig(channels=("epsilon",)),
        model=ModelConfig(name="unet", in_channels=1, out_channels=out_channels, base_channels=4, depth=2),
        training=TrainingConfig(batch_size=2, learning_rate=0.001, epochs=1, seed=42),
        loss=LossConfig(
            lambda_data=1.0,
            lambda_physics=lambda_physics,
            physics_loss=physics_loss,
            masked_physics_residual=MaskedPhysicsResidualConfig(
                edge_exclusion_um=0.0, source_exclusion_um=0.0, interface_exclusion_um=0.0
            ),
        ),
        metrics=MetricsConfig(
            masked_physics_residual=MaskedPhysicsResidualMetricsConfig(
                enabled=masked_metrics_enabled,
                edge_exclusion_um=0.0,
                source_exclusion_um=0.0,
                interface_exclusion_um=0.0,
            )
        ),
        outputs=OutputsConfig(
            run_root=str(tmp_path / "runs"), run_label="test", plot=False, dataset_hash=False
        ),
        prediction_target=prediction_target,
    )


def _standardizer(n_channels: int = 6) -> FieldChannelStandardizer:
    rng = np.random.default_rng(0)
    return FieldChannelStandardizer.fit(rng.standard_normal((4, n_channels, NY, NX)).astype(np.float32))


def _make_evaluator(tmp_path, **kwargs):
    config = _tiny_config(tmp_path, **kwargs)
    n_channels = 2 if config.prediction_target == "scattered_ez" else 6
    standardizer = _standardizer(n_channels)
    evaluator = Evaluator(
        config=config,
        standardizer=standardizer,
        device=torch.device("cpu"),
        wavelength_um=1.0,
        resolution=20,
    )
    return evaluator, config, standardizer


def test_destandardize_roundtrips_transform_and_is_differentiable(tmp_path):
    evaluator, _, standardizer = _make_evaluator(tmp_path)
    rng = np.random.default_rng(1)
    raw = rng.standard_normal((2, 6, NY, NX)).astype(np.float32)
    std = torch.from_numpy(standardizer.transform(raw)).requires_grad_(True)

    raw_back = evaluator.destandardize(std)
    # 逆变换还原回 FDTD 原始尺度（与 standardizer 用同一 std 下限）。
    np.testing.assert_allclose(raw_back.detach().numpy(), raw, atol=1e-5)
    # 可微：autograd 图保留，梯度能回传。
    raw_back.sum().backward()
    assert std.grad is not None
    assert torch.isfinite(std.grad).all()


def test_physics_enabled_reflects_loss_config(tmp_path):
    assert _make_evaluator(tmp_path)[0].physics_enabled is False  # lambda=0
    on = _make_evaluator(tmp_path, lambda_physics=0.1, physics_loss="full_domain_curl")[0]
    assert on.physics_enabled is True
    # lambda 为 0 时即便 physics_loss 非 none 也不启用。
    zero = _make_evaluator(tmp_path, lambda_physics=0.0, physics_loss="full_domain_curl")[0]
    assert zero.physics_enabled is False


def test_compute_loss_supervised_has_zero_physics_and_flows_gradient(tmp_path):
    evaluator, _, _ = _make_evaluator(tmp_path)  # lambda_physics=0
    pred = torch.randn(2, 6, NY, NX, requires_grad=True)
    target = torch.randn(2, 6, NY, NX)
    epsilon = torch.ones(2, NY, NX)

    total, data, physics = evaluator.compute_loss(pred, target, epsilon=epsilon)
    assert total.requires_grad
    assert float(physics) == 0.0  # lambda_physics=0 -> 物理项整体跳过为 0
    assert float(data) >= 0.0
    total.backward()
    assert pred.grad is not None


def test_compute_loss_full_domain_curl_is_finite(tmp_path):
    evaluator, _, _ = _make_evaluator(
        tmp_path, lambda_physics=0.1, physics_loss="full_domain_curl"
    )
    pred = torch.randn(2, 6, NY, NX)
    target = torch.randn(2, 6, NY, NX)
    epsilon = torch.full((2, NY, NX), 2.25)

    total, data, physics = evaluator.compute_loss(
        pred, target, epsilon=epsilon, physics_prediction=pred
    )
    assert torch.isfinite(total)
    assert float(physics) >= 0.0


def test_build_mask_returns_none_when_disabled(tmp_path):
    evaluator, _, _ = _make_evaluator(tmp_path)
    epsilon = torch.ones(2, 1, NY, NX)
    src = torch.full((2,), -4.5)
    assert evaluator.build_mask(epsilon, src) is None
    # 未启用时不进入掩膜分支，缺 source_x 也不报错。
    assert evaluator.build_mask(epsilon, None) is None


def test_build_mask_returns_bool_tensor_when_metrics_enabled(tmp_path):
    evaluator, _, _ = _make_evaluator(tmp_path, masked_metrics_enabled=True)
    epsilon = torch.ones(2, 1, NY, NX)
    src = torch.full((2,), -4.5)
    mask = evaluator.build_mask(epsilon, src)
    assert mask is not None
    assert mask.dtype == torch.bool
    assert mask.shape == (2, NY, NX)


def test_build_mask_raises_when_source_missing_but_enabled(tmp_path):
    evaluator, _, _ = _make_evaluator(tmp_path, masked_metrics_enabled=True)
    epsilon = torch.ones(2, 1, NY, NX)
    with pytest.raises(ValueError, match="source_position_x_um"):
        evaluator.build_mask(epsilon, None)


def _tiny_loader(standardizer, n=3):
    rng = np.random.default_rng(n)
    inputs = torch.randn(n, 1, NY, NX)
    fields_std = torch.from_numpy(
        standardizer.transform(rng.standard_normal((n, 6, NY, NX)).astype(np.float32))
    )
    epsilon = torch.ones(n, 1, NY, NX)
    incident = torch.zeros(n, 6, NY, NX)  # total-mode tests ignore it
    return DataLoader(TensorDataset(inputs, fields_std, epsilon, incident), batch_size=2)


def test_collect_predictions_shapes_and_loss_metrics(tmp_path):
    evaluator, _, standardizer = _make_evaluator(tmp_path)
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    loader = _tiny_loader(standardizer, n=3)

    preds, targets, eps, mask, loss_metrics = evaluator.collect_predictions(model, loader)
    assert preds.shape == (3, 6, NY, NX)
    assert targets.shape == (3, 6, NY, NX)
    assert eps.shape == (3, NY, NX)
    assert mask is None  # loader 无掩膜列
    assert set(loss_metrics) == {"total_loss", "data_loss", "physics_loss"}
    assert all(np.isfinite(v) for v in loss_metrics.values())

    # compute_loss=False -> 空 loss dict。
    *_, no_loss = evaluator.collect_predictions(model, loader, compute_loss=False)
    assert no_loss == {}


def test_split_row_carries_epoch_split_and_metrics(tmp_path):
    evaluator, _, standardizer = _make_evaluator(tmp_path)
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    loader = _tiny_loader(standardizer, n=2)

    row = evaluator.split_row(model, loader, epoch=7, split="validation")
    assert row["epoch"] == 7
    assert row["split"] == "validation"
    for key in (
        "total_loss",
        "data_loss",
        "physics_loss",
        "supervised_field_error",
        "physics_residual",
        "relative_field_error",
        "relative_field_error_median",
    ):
        assert key in row


def test_test_checkpoint_returns_none_without_loader(tmp_path):
    evaluator, _, _ = _make_evaluator(tmp_path)
    assert evaluator.test_checkpoint(tmp_path / "absent.pt", None) is None


def test_test_checkpoint_evaluates_saved_model(tmp_path):
    evaluator, config, standardizer = _make_evaluator(tmp_path)
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    path = tmp_path / "m.pt"
    save_checkpoint(
        path,
        model=model,
        config=config,
        standardizer=standardizer,
        device=torch.device("cpu"),
        epoch=1,
        selection_metric=None,
    )
    loader = _tiny_loader(standardizer, n=2)

    metrics = evaluator.test_checkpoint(path, loader)
    assert metrics is not None
    for key in ("total_loss", "data_loss", "physics_loss", "relative_field_error_median"):
        assert key in metrics
    assert all(np.isfinite(metrics[k]) for k in ("total_loss", "data_loss", "physics_loss"))



def test_reconstruct_total_in_scattered_mode_adds_incident(tmp_path):
    """ADR-0015: scattered 目标下 reconstruct_total = destandardize + incident。"""
    evaluator, _, standardizer = _make_evaluator(tmp_path, prediction_target="scattered")
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((2, 6, NY, NX)).astype(np.float32)
    pred_std = torch.from_numpy(standardizer.transform(raw)).requires_grad_(True)
    incident = torch.from_numpy(rng.standard_normal((2, 6, NY, NX)).astype(np.float32))

    total = evaluator.reconstruct_total(pred_std, incident)
    expected = torch.from_numpy(raw) + incident
    np.testing.assert_allclose(total.detach().numpy(), expected.numpy(), atol=1e-5)
    # 可微：物理残差路径需保留 autograd 图。
    total.sum().backward()
    assert pred_std.grad is not None and torch.isfinite(pred_std.grad).all()


def test_reconstruct_total_in_total_mode_ignores_incident(tmp_path):
    """total 目标（监督基线）下 reconstruct_total = destandardize，忽略 incident。"""
    evaluator, _, standardizer = _make_evaluator(tmp_path, prediction_target="total")
    rng = np.random.default_rng(8)
    raw = rng.standard_normal((2, 6, NY, NX)).astype(np.float32)
    pred_std = torch.from_numpy(standardizer.transform(raw))
    incident = torch.from_numpy(rng.standard_normal((2, 6, NY, NX)).astype(np.float32))

    total = evaluator.reconstruct_total(pred_std, incident)
    expected = torch.from_numpy(raw)
    np.testing.assert_allclose(total.detach().numpy(), expected.numpy(), atol=1e-5)


def test_scattered_roundtrip_pred_total_equals_target_total(tmp_path):
    """ADR-0015 往返：pred_total = pred_sct + incident 与目标总场一致。

    标准化在散射场上拟合；去标准化后加回标定入射场即重构总场，与原总场相对误差为 0。
    """
    from maxwell_train.metrics import relative_field_error_per_case
    from maxwell_train.standardization import FieldChannelStandardizer
    from maxwell_train.target import reconstruct_total_fields, scattered_fields

    rng = np.random.default_rng(9)
    # 真值总场与标定入射场（raw 尺度）。
    total_raw = rng.standard_normal((3, 6, NY, NX)).astype(np.float32)
    incident_raw = rng.standard_normal((3, 6, NY, NX)).astype(np.float32) * 0.3
    scattered_raw = scattered_fields(total_raw, incident_raw)

    standardizer = FieldChannelStandardizer.fit(scattered_raw)
    # 模型"完美"预测散射场：pred_sct_std = transform(scattered_raw)。
    pred_sct_std = torch.from_numpy(standardizer.transform(scattered_raw))
    incident_t = torch.from_numpy(incident_raw)

    evaluator, _, _ = _make_evaluator(tmp_path, prediction_target="scattered")
    # 用该 standardizer 覆盖 _make_evaluator 内随机拟合的，保证往返精确。
    evaluator._standardizer = standardizer
    pred_total = evaluator.reconstruct_total(pred_sct_std, incident_t)

    rel = relative_field_error_per_case(pred_total, torch.from_numpy(total_raw))
    np.testing.assert_allclose(rel, np.zeros_like(rel), atol=1e-5)



# --- issue #31: scattered_ez（Ez 预测 + Faraday 推导）模式 ---


def test_reconstruct_total_in_scattered_ez_mode_delegates_to_faraday(tmp_path):
    """scattered_ez 模式：reconstruct_total 去标准化 2 通道 Ez，切片 incident 的 Ez
    通道，交由 reconstruct_total_from_ez（Faraday 推导 H）重构 6 通道总场。"""
    import math

    evaluator, _, standardizer = _make_evaluator(tmp_path, prediction_target="scattered_ez")
    assert standardizer.num_channels == 2
    rng = np.random.default_rng(11)
    raw_scat_ez = rng.standard_normal((2, 2, NY, NX)).astype(np.float32)
    pred_std = torch.from_numpy(standardizer.transform(raw_scat_ez)).requires_grad_(True)
    incident = torch.from_numpy(rng.standard_normal((2, 6, NY, NX)).astype(np.float32))

    total = evaluator.reconstruct_total(pred_std, incident)
    assert total.shape == (2, 6, NY, NX)
    omega = 2.0 * math.pi / 1.0
    expected = reconstruct_total_from_ez(
        torch.from_numpy(raw_scat_ez), incident[:, 4:6], omega=omega, resolution=20
    )
    np.testing.assert_allclose(total.detach().numpy(), expected.numpy(), atol=1e-5)
    # 可微：物理残差路径需保留 autograd 图。
    total.sum().backward()
    assert pred_std.grad is not None and torch.isfinite(pred_std.grad).all()


def test_compute_loss_masked_ez_wave_is_finite_and_flows(tmp_path):
    """scattered_ez + masked_ez_wave：损失分项有限、物理项非负、梯度可回传。"""
    evaluator, _, standardizer = _make_evaluator(
        tmp_path,
        prediction_target="scattered_ez",
        lambda_physics=1e-4,
        physics_loss="masked_ez_wave",
    )
    rng = np.random.default_rng(3)
    pred_std = torch.randn(2, 2, NY, NX, requires_grad=True)
    target_std = torch.randn(2, 2, NY, NX)
    epsilon = torch.full((2, NY, NX), 2.25)
    incident = torch.from_numpy(rng.standard_normal((2, 6, NY, NX)).astype(np.float32))
    mask = torch.ones((2, NY, NX), dtype=torch.bool)

    physics_pred = evaluator.reconstruct_total(pred_std, incident)
    total, data, physics = evaluator.compute_loss(
        pred_std, target_std, epsilon=epsilon,
        physics_prediction=physics_pred, clean_interior_mask=mask,
    )
    assert torch.isfinite(total)
    assert float(data) >= 0.0
    assert float(physics) >= 0.0
    total.backward()
    assert pred_std.grad is not None and torch.isfinite(pred_std.grad).all()


def _ez_loader(standardizer, n=3):
    rng = np.random.default_rng(n + 100)
    inputs = torch.randn(n, 1, NY, NX)
    fields_std = torch.from_numpy(
        standardizer.transform(rng.standard_normal((n, 2, NY, NX)).astype(np.float32))
    )
    epsilon = torch.ones(n, 1, NY, NX)
    incident = torch.from_numpy(rng.standard_normal((n, 6, NY, NX)).astype(np.float32))
    mask = torch.ones((n, NY, NX), dtype=torch.bool)
    return DataLoader(
        TensorDataset(inputs, fields_std, epsilon, incident, mask), batch_size=2
    )


def test_split_row_in_scattered_ez_mode(tmp_path):
    """端到端：scattered_ez 模式 split_row 产出 6 通道重构总场指标、损失有限。"""
    evaluator, config, standardizer = _make_evaluator(
        tmp_path,
        prediction_target="scattered_ez",
        lambda_physics=1e-4,
        physics_loss="masked_ez_wave",
    )
    assert config.model.out_channels == 2
    model = UNet(in_channels=1, out_channels=2, base_channels=4, depth=2)
    loader = _ez_loader(standardizer, n=3)

    preds, targets, eps, mask, loss_metrics = evaluator.collect_predictions(model, loader)
    assert preds.shape == (3, 6, NY, NX)  # 重构总场恒为 6 通道
    assert targets.shape == (3, 6, NY, NX)
    assert all(np.isfinite(v) for v in loss_metrics.values())

    row = evaluator.split_row(model, loader, epoch=1, split="test")
    for key in (
        "total_loss", "data_loss", "physics_loss",
        "relative_field_error", "relative_field_error_median",
    ):
        assert key in row
        assert row[key] is None or np.isfinite(row[key])


def test_scattered_ez_roundtrip_near_zero_on_consistent_field(tmp_path):
    """完美预测真值散射 Ez -> Faraday 推导 -> 重构总场，相对误差为离散量级（seam 2）。"""
    import math
    from maxwell_train.metrics import relative_field_error_per_case

    ny, nx = 60, 80
    res = 40
    dx = 1.0 / res
    omega = 2.0 * math.pi
    x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dx
    y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dx
    X, Y = np.meshgrid(x, y)

    def _pw(theta_deg, amp):
        th = math.radians(theta_deg)
        kx, ky = omega * math.cos(th), omega * math.sin(th)
        ez = amp * np.exp(1j * (kx * X + ky * Y))
        hx = (ky / omega) * ez
        hy = -(kx / omega) * ez
        return hx, hy, ez

    hx_i, hy_i, ez_i = _pw(0.0, 1.0)
    hx_s, hy_s, ez_s = _pw(30.0, 0.3)
    total = np.stack(
        [hx_i.real + hx_s.real, hx_i.imag + hx_s.imag,
         hy_i.real + hy_s.real, hy_i.imag + hy_s.imag,
         ez_i.real + ez_s.real, ez_i.imag + ez_s.imag],
        axis=0,
    ).astype(np.float32)[None]  # [1, 6, ny, nx]
    incident = np.stack(
        [hx_i.real, hx_i.imag, hy_i.real, hy_i.imag, ez_i.real, ez_i.imag], axis=0
    ).astype(np.float32)[None]  # β=1 标定入射场（先验与实际入射一致）

    from maxwell_train.target import scattered_ez_fields
    scat_ez = scattered_ez_fields(total, incident)  # [1, 2, ny, nx]
    standardizer = FieldChannelStandardizer.fit(scat_ez)
    pred_std = torch.from_numpy(standardizer.transform(scat_ez))  # 完美预测
    incident_t = torch.from_numpy(incident)

    evaluator, _, _ = _make_evaluator(tmp_path, prediction_target="scattered_ez")
    evaluator._standardizer = standardizer
    evaluator._wavelength_um = 1.0
    evaluator._resolution = res
    pred_total = evaluator.reconstruct_total(pred_std, incident_t)

    rel = relative_field_error_per_case(pred_total, torch.from_numpy(total))
    assert float(rel[0]) < 0.1
