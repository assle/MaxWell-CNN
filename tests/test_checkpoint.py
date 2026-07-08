"""checkpoint 模块的直接单测：payload schema 与 save/load 往返（架构 #1，Shape A）。

验证 checkpoint 是 payload schema 的唯一 owner：保存的键集合、state dict 落到
CPU、standardizer 可往返，以及从 checkpoint 重建的模型前向与原模型一致。
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # 无 PyTorch 时跳过本文件

from maxwell_train.checkpoint import (  # noqa: E402
    load_model_from_checkpoint,
    save_checkpoint,
    to_cpu_state_dict,
)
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
from maxwell_train.models.unet import UNet  # noqa: E402
from maxwell_train.standardization import FieldChannelStandardizer  # noqa: E402


def _tiny_config(tmp_path) -> TrainConfig:
    """构造一个最小合法 TrainConfig，无需 YAML / HDF5（直接用 dataclass）。"""
    return TrainConfig(
        dataset=DatasetConfig(path=str(tmp_path / "data.h5")),
        split=SplitConfig(
            strategy="parameter_held_out",
            test_incident_angle_min_deg=60.0,
            validation_fraction=0.25,
            seed=42,
        ),
        inputs=InputsConfig(channels=("epsilon",)),
        model=ModelConfig(name="unet", in_channels=1, out_channels=6, base_channels=4, depth=2),
        training=TrainingConfig(batch_size=2, learning_rate=0.001, epochs=1, seed=42),
        loss=LossConfig(
            lambda_data=1.0,
            lambda_physics=0.0,
            physics_loss="none",
            masked_physics_residual=MaskedPhysicsResidualConfig(
                edge_exclusion_um=0.0, source_exclusion_um=0.0, interface_exclusion_um=0.0
            ),
        ),
        metrics=MetricsConfig(
            masked_physics_residual=MaskedPhysicsResidualMetricsConfig(
                enabled=False,
                edge_exclusion_um=0.0,
                source_exclusion_um=0.0,
                interface_exclusion_um=0.0,
            )
        ),
        outputs=OutputsConfig(
            run_root=str(tmp_path / "runs"), run_label="test", plot=False, dataset_hash=False
        ),
    )


def _make_standardizer() -> FieldChannelStandardizer:
    rng = np.random.default_rng(0)
    fields = rng.standard_normal((4, 6, 12, 16)).astype(np.float32)
    return FieldChannelStandardizer.fit(fields)


def test_to_cpu_state_dict_detaches_and_moves_to_cpu():
    tensor = torch.ones(3, requires_grad=True)
    out = to_cpu_state_dict({"w": tensor})
    assert out["w"].device.type == "cpu"
    assert out["w"].requires_grad is False


def test_save_checkpoint_writes_full_payload_on_cpu(tmp_path):
    config = _tiny_config(tmp_path)
    standardizer = _make_standardizer()
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    path = tmp_path / "ckpt.pt"

    save_checkpoint(
        path,
        model=model,
        config=config,
        standardizer=standardizer,
        device=torch.device("cpu"),
        epoch=3,
        selection_metric=0.125,
    )

    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert set(payload) == {
        "model_state_dict",
        "model_config",
        "standardizer",
        "lambda_data",
        "lambda_physics",
        "device",
        "epoch",
        "selection_metric",
    }
    assert payload["epoch"] == 3
    assert payload["selection_metric"] == pytest.approx(0.125)
    assert payload["device"] == "cpu"
    assert payload["model_config"] == {
        "in_channels": 1,
        "out_channels": 6,
        "base_channels": 4,
        "depth": 2,
    }
    # state dict 存于 CPU，使 checkpoint 设备无关。
    for value in payload["model_state_dict"].values():
        assert value.device.type == "cpu"
    # standardizer payload 可往返还原。
    restored = FieldChannelStandardizer.from_dict(payload["standardizer"])
    assert list(restored.field_component_order) == list(standardizer.field_component_order)
    np.testing.assert_allclose(restored.mean, standardizer.mean)
    np.testing.assert_allclose(restored.std, standardizer.std)


def test_load_model_from_checkpoint_reproduces_forward(tmp_path):
    config = _tiny_config(tmp_path)
    standardizer = _make_standardizer()
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    model.eval()
    path = tmp_path / "ckpt.pt"

    inputs = torch.randn(2, 1, 12, 16, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = model(inputs)

    save_checkpoint(
        path,
        model=model,
        config=config,
        standardizer=standardizer,
        device=torch.device("cpu"),
        epoch=1,
        selection_metric=None,
    )

    loaded = load_model_from_checkpoint(path, device=torch.device("cpu"))
    assert loaded.training is False  # 加载后处于 eval 模式
    with torch.no_grad():
        got = loaded(inputs)
    # 从 checkpoint 自带 model_config 重建结构并加载权重，前向应与原模型一致。
    assert torch.allclose(got, expected, atol=1e-6)


def test_load_model_from_checkpoint_ignores_external_config(tmp_path):
    # load_model_from_checkpoint 不接受外部 config：结构读自 checkpoint 自带 model_config，
    # 保证加载到的结构与保存时完全一致。
    config = _tiny_config(tmp_path)
    standardizer = _make_standardizer()
    model = UNet(in_channels=1, out_channels=6, base_channels=4, depth=2)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        config=config,
        standardizer=standardizer,
        device=torch.device("cpu"),
        epoch=1,
        selection_metric=None,
    )
    import inspect

    sig = inspect.signature(load_model_from_checkpoint)
    assert "config" not in sig.parameters
    loaded = load_model_from_checkpoint(path, device=torch.device("cpu"))
    inputs = torch.randn(2, 1, 12, 16)
    with torch.no_grad():
        out = loaded(inputs)
    # 从 checkpoint 自带 model_config 重建：输出通道数与保存时一致（6）。
    assert out.shape == (2, 6, 12, 16)
