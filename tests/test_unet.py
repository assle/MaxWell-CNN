from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # skips the whole module when PyTorch is absent

from maxwell_train.models.unet import UNet  # noqa: E402


def _forward_shape(in_channels, out_channels, base_channels, depth, batch, ny, nx):
    model = UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
    )
    model.eval()
    x = torch.zeros((batch, in_channels, ny, nx), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    return tuple(y.shape)


def test_model_accepts_batched_input_and_returns_six_channels():
    shape = _forward_shape(
        in_channels=6, out_channels=6, base_channels=8, depth=3, batch=2, ny=64, nx=64
    )
    assert shape == (2, 6, 64, 64)


def test_model_preserves_power_of_two_spatial_shape():
    shape = _forward_shape(
        in_channels=6, out_channels=6, base_channels=8, depth=4, batch=1, ny=128, nx=128
    )
    assert shape == (1, 6, 128, 128)


def test_model_handles_real_hdf5_shape_122_202():
    # The exported lens_sweep_v1 grid is [122, 202] — odd and non-power-of-two.
    shape = _forward_shape(
        in_channels=6, out_channels=6, base_channels=8, depth=4, batch=1, ny=122, nx=202
    )
    assert shape == (1, 6, 122, 202)


def test_model_handles_small_odd_shape():
    shape = _forward_shape(
        in_channels=6, out_channels=6, base_channels=8, depth=3, batch=2, ny=33, nx=37
    )
    assert shape == (2, 6, 33, 37)


def test_model_is_configurable_in_channels():
    shape = _forward_shape(
        in_channels=4, out_channels=6, base_channels=8, depth=3, batch=1, ny=32, nx=32
    )
    assert shape == (1, 6, 32, 32)


def test_model_is_configurable_out_channels():
    shape = _forward_shape(
        in_channels=6, out_channels=6, base_channels=8, depth=3, batch=1, ny=32, nx=32
    )
    assert shape[1] == 6


def test_model_is_configurable_base_channels_and_depth():
    # Smaller base_channels / shallower depth still produces correct output shape.
    model = UNet(in_channels=6, out_channels=6, base_channels=4, depth=2)
    model.eval()
    x = torch.zeros((1, 6, 50, 50), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (1, 6, 50, 50)
    # base_channels controls first encoder width.
    assert model.encoders[0][0].out_channels == 4


def test_depth_caps_downsampling_steps():
    # depth controls the number of downsampling levels; the deepest encoder
    # width is base_channels * 2**(depth-1) and the bottleneck doubles once
    # more to base_channels * 2**depth.
    model = UNet(in_channels=6, out_channels=6, base_channels=8, depth=3)
    assert len(model.encoders) == 3
    # Deepest encoder width.
    assert model.encoders[-1][0].out_channels == 8 * (2 ** (3 - 1))
    # Bottleneck doubles once more beyond the deepest encoder.
    assert model.bottleneck[0].out_channels == 8 * (2 ** 3)


def test_model_output_is_finite_for_normal_input():
    model = UNet(in_channels=6, out_channels=6, base_channels=8, depth=3)
    model.eval()
    torch.manual_seed(0)
    x = torch.randn((2, 6, 64, 64), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert torch.isfinite(y).all()


def test_model_gradients_flow():
    model = UNet(in_channels=6, out_channels=6, base_channels=8, depth=3)
    model.train()
    x = torch.randn((1, 6, 32, 32), dtype=torch.float32)
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    # At least one parameter received a non-None gradient.
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_model_builds_from_train_unet_v1_config():
    from maxwell_train.config import load_train_config

    cfg = load_train_config("configs/archive/train_unet_heprior_lphys_0.yaml")
    model = UNet(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        base_channels=cfg.model.base_channels,
        depth=cfg.model.depth,
    )
    model.eval()
    x = torch.zeros((1, cfg.model.in_channels, 122, 202), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (1, cfg.model.out_channels, 122, 202)


def test_unet_module_does_not_import_meep_backend():
    """ADR-0005: the model must not import the Meep backend."""
    import ast

    import maxwell_train.models.unet as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"unet imports meep backend: {meep_imports}"
