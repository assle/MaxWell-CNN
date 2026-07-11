from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from maxwell_train.standardization import (
    FIELD_COMPONENT_ORDER,
    FieldChannelStandardizer,
)


def _make_fields(n: int = 8, ny: int = 6, nx: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Distinct per-channel scale/offset so dataset-level per-channel stats differ.
    offsets = np.array([0.0, 1.0, -2.0, 0.5, 3.0, -1.0], dtype=np.float32)
    scales = np.array([1.0, 0.5, 2.0, 0.25, 1.5, 4.0], dtype=np.float32)
    fields = rng.normal(size=(n, 6, ny, nx)).astype(np.float32) * scales[None, :, None, None]
    fields = fields + offsets[None, :, None, None]
    return fields


def test_field_channel_order_constant():
    assert FIELD_COMPONENT_ORDER == (
        "hx_real",
        "hx_imag",
        "hy_real",
        "hy_imag",
        "ez_real",
        "ez_imag",
    )
    assert len(FIELD_COMPONENT_ORDER) == 6


def test_fit_computes_dataset_level_per_channel_statistics():
    fields = _make_fields(n=8, ny=6, nx=8)

    standardizer = FieldChannelStandardizer.fit(fields)

    assert standardizer.mean.shape == (6,)
    assert standardizer.std.shape == (6,)

    # Statistics are computed over the whole dataset (all N*Ny*Nx samples),
    # separately per channel — not per-sample and not pooled across channels.
    for c in range(6):
        flat = fields[:, c, :, :].reshape(-1)
        assert standardizer.mean[c] == pytest.approx(float(flat.mean()))
        assert standardizer.std[c] == pytest.approx(float(flat.std()), rel=1e-5)

    # The six channels have distinct statistics here (by construction).
    assert len(set(np.round(standardizer.mean, 4).tolist())) == 6


def test_transform_zero_mean_unit_std():
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    transformed = standardizer.transform(fields)

    assert transformed.shape == fields.shape
    assert transformed.dtype == np.float32
    for c in range(6):
        assert transformed[:, c, :, :].mean() == pytest.approx(0.0, abs=1e-5)
        assert transformed[:, c, :, :].std() == pytest.approx(1.0, abs=1e-4)


def test_transform_is_reversible():
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    transformed = standardizer.transform(fields)
    recovered = standardizer.inverse_transform(transformed)

    assert recovered.shape == fields.shape
    np.testing.assert_allclose(recovered, fields, atol=1e-4)


def test_inverse_transform_recovers_raw_scale_predictions():
    # Physics residual code operates in raw (de-standardized) FDTD scale.
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    # Simulate a model prediction in standardized space for one sample.
    transformed = standardizer.transform(fields)
    prediction_standardized = transformed[5:6]  # [1, 6, Ny, Nx]

    raw_prediction = standardizer.inverse_transform(prediction_standardized)

    assert raw_prediction.shape == (1, 6, 6, 8)
    np.testing.assert_allclose(raw_prediction[0], fields[5], atol=1e-4)


def test_transform_does_not_modify_input_array():
    fields = _make_fields()
    fields_copy = fields.copy()

    standardizer = FieldChannelStandardizer.fit(fields)
    _ = standardizer.transform(fields)

    # The raw field array passed in is left untouched.
    np.testing.assert_array_equal(fields, fields_copy)


def test_transform_and_inverse_are_consistent_for_arbitrary_array():
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    # Inverse(transform(x)) == x must hold for arbitrary standardized arrays,
    # including ones the standardizer never saw.
    arbitrary = np.random.default_rng(99).normal(size=(3, 6, 6, 8)).astype(np.float32)
    roundtrip = standardizer.inverse_transform(standardizer.transform(arbitrary))
    np.testing.assert_allclose(roundtrip, arbitrary, atol=1e-4)


def test_fit_accepts_dataset_like_source():
    # A dataset-like object exposing __getitem__ returning a DatasetRow with .fields
    # must also be fittable, so training can fit from the loader without materializing.
    from maxwell_train.dataset import DatasetRow

    fields = _make_fields(n=5, ny=6, nx=8)

    class _FakeDataset:
        def __init__(self, data):
            self._data = data

        def __len__(self):
            return len(self._data)

        def __getitem__(self, i):
            return DatasetRow(
                case_id=i,
                epsilon=np.zeros((6, 8), dtype=np.float32),
                fields=self._data[i],
                wavelength_um=1.0,
                incident_angle_deg=0.0,
                params={},
            )

    ds = _FakeDataset(fields)
    standardizer = FieldChannelStandardizer.fit(ds)

    for c in range(6):
        flat = fields[:, c, :, :].reshape(-1)
        assert standardizer.mean[c] == pytest.approx(float(flat.mean()))
        assert standardizer.std[c] == pytest.approx(float(flat.std()), rel=1e-5)


def test_serialization_roundtrip():
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    data = standardizer.to_dict()
    restored = FieldChannelStandardizer.from_dict(data)

    np.testing.assert_allclose(restored.mean, standardizer.mean)
    np.testing.assert_allclose(restored.std, standardizer.std)
    np.testing.assert_array_equal(restored.field_component_order, standardizer.field_component_order)

    # Restored standardizer transforms identically.
    np.testing.assert_allclose(
        restored.transform(fields), standardizer.transform(fields), atol=1e-6
    )


def test_to_dict_is_json_serializable():
    import json

    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    data = standardizer.to_dict()
    serialized = json.dumps(data)  # must not raise
    restored = FieldChannelStandardizer.from_dict(json.loads(serialized))

    np.testing.assert_allclose(restored.mean, standardizer.mean)


def test_fit_infers_channel_count():
    # Generalized (issue #31): standardizer infers channel count from data, so a
    # 2-channel Ez target is fittable just like the 6-channel full-field target.
    two = np.random.default_rng(0).normal(size=(4, 2, 6, 8)).astype(np.float32)
    std2 = FieldChannelStandardizer.fit(two)
    assert std2.num_channels == 2
    assert std2.mean.shape == (2,)

    six = _make_fields()
    std6 = FieldChannelStandardizer.fit(six)
    assert std6.num_channels == 6
    # 6-channel default order is the HDF5 field channel order.
    assert std6.field_component_order == FIELD_COMPONENT_ORDER


def test_transform_rejects_mismatched_channel_count():
    fields = _make_fields()
    standardizer = FieldChannelStandardizer.fit(fields)

    bad = np.random.default_rng(0).normal(size=(4, 5, 6, 8)).astype(np.float32)

    with pytest.raises(ValueError, match="6"):
        standardizer.transform(bad)


def test_from_dict_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        FieldChannelStandardizer.from_dict(
            {"mean": [0.0, 1.0, 2.0, 3.0], "std": [1.0, 1.0, 1.0]}
        )


def test_zero_std_does_not_produce_nan():
    # A constant channel has std == 0; transform must guard against division by zero
    # so it does not produce NaN/Inf.
    fields = _make_fields()
    fields[:, 2, :, :] = 7.5  # constant channel

    standardizer = FieldChannelStandardizer.fit(fields)
    transformed = standardizer.transform(fields)

    assert standardizer.std[2] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(transformed).all()
    # Constant channel standardizes to zero.
    np.testing.assert_allclose(transformed[:, 2, :, :], 0.0, atol=1e-6)

    # Still reversible.
    recovered = standardizer.inverse_transform(transformed)
    np.testing.assert_allclose(recovered, fields, atol=1e-4)


def test_standardizer_does_not_import_meep_backend():
    """ADR-0005: training-side standardization must not import the Meep backend."""
    import ast

    import maxwell_train.standardization as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"standardization imports meep backend: {meep_imports}"
