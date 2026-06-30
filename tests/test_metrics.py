from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skips when PyTorch is absent

from maxwell_train.metrics import (  # noqa: E402
    FIELD_COMPONENT_ORDER,
    evaluate_split,
    per_channel_relative_field_error,
    per_channel_relative_field_error_per_case,
    relative_field_error,
    relative_field_error_per_case,
    split_summary,
    per_channel_split_summary,
    summarize_metrics,
    _json_clean,
)


def _case(*, n: int = 6, ny: int = 4, nx: int = 5, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn((n, ny, nx), dtype=torch.float32, generator=g)


def test_relative_field_error_full_field_l2_ratio():
    pred = _case(seed=1)
    target = _case(seed=2)

    got = relative_field_error(pred, target)

    diff = (pred - target).flatten()
    expected = float(
        torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(target.flatten()) + 1e-12)
    )
    assert got == pytest.approx(expected, rel=1e-6)


def test_relative_field_error_perfect_prediction_is_zero():
    target = _case(seed=3)
    assert relative_field_error(target, target) == pytest.approx(0.0, abs=1e-7)


def test_relative_field_error_zero_prediction_vs_nonzero_target():
    target = _case(seed=4)
    pred = torch.zeros_like(target)

    got = relative_field_error(pred, target)

    # ||0 - target|| / ||target|| = 1.0
    assert got == pytest.approx(1.0, rel=1e-6)


def test_relative_field_error_validates_shape_mismatch():
    pred = _case(seed=1)
    target = torch.randn((6, 4, 6), dtype=torch.float32)
    with pytest.raises(ValueError, match="must match"):
        relative_field_error(pred, target)


def test_relative_field_error_validates_channel_count():
    pred = torch.randn((3, 4, 5), dtype=torch.float32)
    target = torch.randn((3, 4, 5), dtype=torch.float32)
    with pytest.raises(ValueError, match="6 field channels"):
        relative_field_error(pred, target)


def test_relative_field_error_per_case_matches_single_case():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)  # [2,6,4,5]
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)

    per_case = relative_field_error_per_case(pred, target)
    assert per_case.shape == (2,)
    assert per_case[0] == pytest.approx(relative_field_error(pred[0], target[0]))
    assert per_case[1] == pytest.approx(relative_field_error(pred[1], target[1]))


def test_per_channel_relative_field_error_channel_order():
    pred = _case(seed=1)
    target = _case(seed=2)

    got = per_channel_relative_field_error(pred, target)

    # Keys follow the stable field channel order.
    assert list(got.keys()) == list(FIELD_COMPONENT_ORDER)
    # Each channel value is the channel-only L2 ratio.
    for i, name in enumerate(FIELD_COMPONENT_ORDER):
        diff = (pred[i] - target[i]).flatten()
        denom = torch.linalg.vector_norm(target[i].flatten()) + 1e-12
        assert got[name] == pytest.approx(
            float(torch.linalg.vector_norm(diff) / denom), rel=1e-6
        )


def test_per_channel_relative_field_error_per_case_matches_single_case():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)

    per_case = per_channel_relative_field_error_per_case(pred, target)
    assert per_case.shape == (2, 6)
    for c, name in enumerate(FIELD_COMPONENT_ORDER):
        single = per_channel_relative_field_error(pred[0], target[0])[name]
        assert per_case[0, c] == pytest.approx(single, rel=1e-6)


def test_split_summary_mean_median_p90_max():
    values = [1.0, 2.0, 3.0, 4.0, 10.0]
    summary = split_summary(values)

    assert summary["mean"] == pytest.approx(4.0)
    assert summary["median"] == pytest.approx(3.0)
    assert summary["max"] == pytest.approx(10.0)
    # numpy linear-interpolation percentile of [1,2,3,4,10] at 90.
    assert summary["p90"] == pytest.approx(float(np.percentile(values, 90)))


def test_split_summary_empty_returns_none_values():
    summary = split_summary([])
    assert summary == {"mean": None, "median": None, "p90": None, "max": None}


def test_per_channel_split_summary_structure():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)
    per_case = per_channel_relative_field_error_per_case(pred, target)

    summary = per_channel_split_summary(per_case)

    assert list(summary.keys()) == list(FIELD_COMPONENT_ORDER)
    for name, channel_summary in summary.items():
        assert set(channel_summary.keys()) == {"mean", "median", "p90", "max"}


def test_evaluate_split_keeps_existing_metrics_and_adds_relative_error():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)
    epsilon = torch.ones((2, 4, 5), dtype=torch.float32)

    metrics = evaluate_split(
        pred, target, epsilon=epsilon, wavelength_um=1.0, resolution=40
    )

    # Existing contract preserved.
    assert "supervised_field_error" in metrics
    assert "physics_residual" in metrics
    # New relative field error summary keys.
    for key in (
        "relative_field_error",
        "relative_field_error_mean",
        "relative_field_error_median",
        "relative_field_error_p90",
        "relative_field_error_max",
    ):
        assert key in metrics
    # median mirrors the convenience singular key.
    assert metrics["relative_field_error"] == metrics["relative_field_error_median"]
    # Per-channel summary present with the stable channel order.
    assert list(metrics["per_channel_relative_field_error"].keys()) == list(FIELD_COMPONENT_ORDER)


def test_evaluate_split_adds_masked_prediction_and_target_residuals_when_masked():
    pred = torch.stack([_case(ny=6, nx=7, seed=1), _case(ny=6, nx=7, seed=3)], dim=0)
    target = torch.stack([_case(ny=6, nx=7, seed=2), _case(ny=6, nx=7, seed=4)], dim=0)
    epsilon = torch.ones((2, 6, 7), dtype=torch.float32)
    clean_mask = torch.zeros((2, 6, 7), dtype=torch.bool)
    clean_mask[:, 2:4, 2:5] = True

    metrics = evaluate_split(
        pred,
        target,
        epsilon=epsilon,
        wavelength_um=1.0,
        resolution=40,
        clean_interior_mask=clean_mask,
    )

    assert metrics["full_domain_physics_residual"] == metrics["physics_residual"]
    assert "masked_pred_residual" in metrics
    assert "masked_target_residual" in metrics
    assert metrics["masked_pred_residual"] >= 0.0
    assert metrics["masked_target_residual"] >= 0.0
    assert "masked_residual_ratio" not in metrics
    assert "masked_residual_pass" not in metrics


def test_evaluate_split_output_is_json_serializable():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)
    epsilon = torch.ones((2, 4, 5), dtype=torch.float32)

    metrics = evaluate_split(
        pred, target, epsilon=epsilon, wavelength_um=1.0, resolution=40
    )

    # Must round-trip through json without raising (no numpy/NaN leakage).
    text = json.dumps(metrics, sort_keys=True)
    restored = json.loads(text)
    assert restored["supervised_field_error"] == metrics["supervised_field_error"]


def test_json_clean_converts_nan_and_inf_to_none():
    out = _json_clean({"a": float("nan"), "b": float("inf"), "c": 1.5, "d": [float("-inf"), 2]})
    assert out == {"a": None, "b": None, "c": 1.5, "d": [None, 2]}


def test_json_clean_converts_numpy_scalars():
    out = _json_clean({"a": np.float64(0.25), "b": np.int64(3), "c": np.array([1.0, 2.0])})
    assert out == {"a": 0.25, "b": 3, "c": [1.0, 2.0]}
    # Must be JSON-serializable.
    json.dumps(out)


def test_summarize_metrics_with_relative_error_is_json_serializable():
    pred = torch.stack([_case(seed=1), _case(seed=3)], dim=0)
    target = torch.stack([_case(seed=2), _case(seed=4)], dim=0)
    epsilon = torch.ones((2, 4, 5), dtype=torch.float32)
    test_metrics = evaluate_split(
        pred, target, epsilon=epsilon, wavelength_um=1.0, resolution=40
    )

    summary = summarize_metrics(
        {"test": test_metrics}, lambda_data=1.0, lambda_physics=0.0
    )

    text = json.dumps(summary, sort_keys=True)
    restored = json.loads(text)
    assert "relative_field_error" in restored["test"]
    assert "per_channel_relative_field_error" in restored["test"]


def test_metrics_module_does_not_import_meep_backend():
    """ADR-0005: training-side metrics must not import the Meep backend."""
    import maxwell_train.metrics as metrics_module

    source = Path(metrics_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"metrics imports meep backend: {meep_imports}"
