from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from maxwell_train.config import SplitConfig
from maxwell_train.splits import (
    DatasetSplit,
    build_parameter_held_out_split,
    build_split,
)


def _angles() -> np.ndarray:
    # 15 distinct incident angles: 0,5,...,70 deg, each repeated 3 times
    # (mimicking the real sweep's per-angle grouping).
    base = np.arange(0, 75, 5, dtype=np.float64)
    return np.repeat(base, 3)


def _case_ids() -> np.ndarray:
    return np.arange(len(_angles()), dtype=np.int64)


def test_high_incident_angles_held_out_into_test():
    case_ids = _case_ids()
    angles = _angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.1,
        seed=42,
    )

    test_ids = set(split.test.tolist())
    expected_test_mask = angles >= 60.0
    expected_test_ids = set(case_ids[expected_test_mask].tolist())

    assert test_ids == expected_test_ids
    # Every held-in (non-test) angle is strictly below the threshold.
    assert all(angles[i] < 60.0 for i in split.train.tolist())
    assert all(angles[i] < 60.0 for i in split.validation.tolist())


def test_validation_comes_only_from_non_test_rows():
    case_ids = _case_ids()
    angles = _angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.2,
        seed=7,
    )

    test_set = set(split.test.tolist())
    val_set = set(split.validation.tolist())
    train_set = set(split.train.tolist())

    # Validation rows are a subset of the non-test (train-eligible) rows.
    assert val_set.isdisjoint(test_set)
    assert val_set.issubset(train_set | val_set)
    # All non-test rows are partitioned into train + validation.
    non_test = set(case_ids.tolist()) - test_set
    assert (train_set | val_set) == non_test


def test_train_validation_test_are_disjoint_and_complete():
    case_ids = _case_ids()
    angles = _angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=55.0,
        validation_fraction=0.15,
        seed=1,
    )

    train_set = set(split.train.tolist())
    val_set = set(split.validation.tolist())
    test_set = set(split.test.tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    # Every input case id appears in exactly one split.
    assert train_set | val_set | test_set == set(case_ids.tolist())


def test_fixed_seed_gives_identical_splits():
    case_ids = _case_ids()
    angles = _angles()
    kwargs = dict(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.2,
        seed=123,
    )

    split_a = build_parameter_held_out_split(**kwargs)
    split_b = build_parameter_held_out_split(**kwargs)

    np.testing.assert_array_equal(split_a.train, split_b.train)
    np.testing.assert_array_equal(split_a.validation, split_b.validation)
    np.testing.assert_array_equal(split_a.test, split_b.test)


def test_different_seeds_change_validation_selection():
    case_ids = _case_ids()
    angles = _angles()

    split_a = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.3,
        seed=1,
    )
    split_b = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.3,
        seed=2,
    )

    # Test set is fixed by the hold-out rule (seed-independent).
    np.testing.assert_array_equal(split_a.test, split_b.test)
    # Validation selection should differ for a different seed (with enough rows).
    assert not np.array_equal(split_a.validation, split_b.validation)


def test_validation_fraction_zero_means_no_validation():
    case_ids = _case_ids()
    angles = _angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.0,
        seed=42,
    )

    assert len(split.validation) == 0
    # All non-test rows go to train.
    non_test = set(case_ids.tolist()) - set(split.test.tolist())
    assert set(split.train.tolist()) == non_test


def test_validation_fraction_rounds_to_count():
    case_ids = _case_ids()
    angles = _angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.1,
        seed=42,
    )

    non_test_count = int((angles < 60.0).sum())
    expected_val_count = int(round(0.1 * non_test_count))
    assert len(split.validation) == expected_val_count


def test_rejects_invalid_validation_fraction():
    case_ids = _case_ids()
    angles = _angles()

    for bad_frac in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="validation_fraction"):
            build_parameter_held_out_split(
                case_ids=case_ids,
                incident_angle_deg=angles,
                test_incident_angle_min_deg=60.0,
                validation_fraction=bad_frac,
                seed=42,
            )


def test_rejects_empty_test_set():
    # Threshold above the max angle -> nothing is held out for test.
    case_ids = _case_ids()
    angles = _angles()

    with pytest.raises(ValueError, match="test"):
        build_parameter_held_out_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            test_incident_angle_min_deg=1000.0,
            validation_fraction=0.1,
            seed=42,
        )


def test_rejects_empty_train_set():
    # Threshold at or below the min angle -> everything is test, nothing to train on.
    case_ids = _case_ids()
    angles = _angles()

    with pytest.raises(ValueError, match="train"):
        build_parameter_held_out_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            test_incident_angle_min_deg=0.0,
            validation_fraction=0.1,
            seed=42,
        )


def test_rejects_length_mismatch():
    case_ids = _case_ids()
    angles = _angles()[:-1]  # one shorter

    with pytest.raises(ValueError, match="length"):
        build_parameter_held_out_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            test_incident_angle_min_deg=60.0,
            validation_fraction=0.1,
            seed=42,
        )


def test_build_split_wrapper_accepts_split_config():
    case_ids = _case_ids()
    angles = _angles()

    split = build_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        split=SplitConfig(
            strategy="parameter_held_out",
            test_incident_angle_min_deg=60.0,
            validation_fraction=0.1,
            seed=42,
        ),
    )

    assert isinstance(split, DatasetSplit)
    test_set = set(split.test.tolist())
    assert test_set == set(case_ids[angles >= 60.0].tolist())


def test_build_split_rejects_unsupported_strategy():
    case_ids = _case_ids()
    angles = _angles()

    with pytest.raises(ValueError, match="strategy"):
        build_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            split=SplitConfig(
                strategy="random",
                test_incident_angle_min_deg=60.0,
                validation_fraction=0.1,
                seed=42,
            ),
        )


def test_case_ids_are_preserved_not_row_indices():
    # When case_ids are non-contiguous, the split must return those ids, not
    # positional row indices.
    case_ids = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)
    angles = np.array([0.0, 5.0, 70.0, 10.0, 65.0, 15.0], dtype=np.float64)

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.5,
        seed=0,
    )

    test_set = set(split.test.tolist())
    assert test_set == {102, 104}  # the 70 and 65 degree cases
    assert set(split.train.tolist()) | set(split.validation.tolist()) == {100, 101, 103, 105}


def test_splits_module_does_not_import_meep_backend():
    """ADR-0005: training-side splits must not import the Meep backend."""
    import ast

    import maxwell_train.splits as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"splits imports meep backend: {meep_imports}"
