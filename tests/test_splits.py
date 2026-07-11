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


# issue #27: 加密 incident-angle 数据集 v2 的角度网格（0–55° step 2.5° + {60,65,70}）。
_V2_ANGLE_BASE = np.array(
    [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35,
     37.5, 40, 42.5, 45, 47.5, 50, 52.5, 55, 60, 65, 70],
    dtype=np.float64,
)


def _v2_angles() -> np.ndarray:
    # 26 distinct v2 angles, each repeated 60 times (20 apertures × 3 wavelengths),
    # mirroring the real 1560-case dataset's per-angle grouping.
    return np.repeat(_V2_ANGLE_BASE, 60)


def _v2_case_ids() -> np.ndarray:
    return np.arange(len(_v2_angles()), dtype=np.int64)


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


# --- issue #27: 加密 v2 网格的 parameter-held-out 切分 ---


def test_v2_denser_grid_holds_out_only_60_65_70_into_test():
    """加密 v2 网格仍按 test_incident_angle_min_deg=60 切分：test 恰为
    {60,65,70}（与 v1 逐 case 相同），train/validation 全部 <60°。"""
    case_ids = _v2_case_ids()
    angles = _v2_angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.1,
        seed=42,
    )

    # Test = exactly the {60, 65, 70} cases (3 angles × 60 repeats = 180).
    test_angles = sorted({angles[i] for i in split.test.tolist()})
    assert test_angles == [60.0, 65.0, 70.0]
    assert len(split.test) == 3 * 60

    # Everything held in (train + validation) is strictly below the threshold.
    held_in_ids = set(split.train.tolist()) | set(split.validation.tolist())
    held_in_angles = sorted({angles[i] for i in held_in_ids})
    assert all(a < 60.0 for a in held_in_angles)
    # The held-in angles are exactly the 23 densified <60° angles (0–55° step 2.5°).
    assert held_in_angles == [float(a) for a in _V2_ANGLE_BASE[_V2_ANGLE_BASE < 60.0]]


def test_v2_denser_grid_preserves_55_to_60_extrapolation_span():
    """55° 留在训练侧、60° 留在 test，5° 外推跨度与 A/B（v1）一致。"""
    case_ids = _v2_case_ids()
    angles = _v2_angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.1,
        seed=42,
    )

    test_set = set(split.test.tolist())
    held_in_ids = set(split.train.tolist()) | set(split.validation.tolist())

    # The 55° cases are all held in (train or validation), never test.
    angle_55_ids = {int(cid) for cid in case_ids[angles == 55.0].tolist()}
    assert angle_55_ids.issubset(held_in_ids)
    assert angle_55_ids.isdisjoint(test_set)
    # The 60° cases are all test.
    angle_60_ids = {int(cid) for cid in case_ids[angles == 60.0].tolist()}
    assert angle_60_ids == angle_60_ids & test_set


def test_v2_denser_grid_split_is_disjoint_and_complete():
    case_ids = _v2_case_ids()
    angles = _v2_angles()

    split = build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        test_incident_angle_min_deg=60.0,
        validation_fraction=0.1,
        seed=42,
    )

    train_set = set(split.train.tolist())
    val_set = set(split.validation.tolist())
    test_set = set(split.test.tolist())

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(case_ids.tolist())
    # 1560 cases partition: 180 test (3 angles × 60) + 1380 held in (23 × 60).
    assert len(test_set) == 180
    assert len(train_set) + len(val_set) == 1380


# --- issue #31: random_held_out（跨全角度分层随机留出内插 test）---


def _rh_config(**overrides) -> SplitConfig:
    base = dict(
        strategy="random_held_out",
        test_incident_angle_min_deg=60.0,  # unused by random_held_out
        validation_fraction=0.1,
        test_fraction=0.15,
        seed=42,
    )
    base.update(overrides)
    return SplitConfig(**base)


def test_random_held_out_disjoint_and_complete():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config())

    train_set = set(split.train.tolist())
    val_set = set(split.validation.tolist())
    test_set = set(split.test.tolist())
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(case_ids.tolist())


def test_random_held_out_every_angle_represented_in_test():
    """分层：每个角度值（含 60/65/70°）在 test 中都有代表（user story 3）。"""
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config())

    test_angles = sorted({angles[i] for i in split.test.tolist()})
    assert test_angles == sorted(set(angles.tolist()))
    # 大角度（≥60°）也在 test 中，不再被整组外推留出。
    assert {60.0, 65.0, 70.0}.issubset(set(test_angles))


def test_random_held_out_test_fraction_approximate_per_angle():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(test_fraction=0.15))

    # 每个角度组（60 cases）应有 ~9 个进 test（15%），其余进 train+val。
    for angle in sorted(set(angles.tolist())):
        group_ids = set(case_ids[angles == angle].tolist())
        n_in_test = len(group_ids & set(split.test.tolist()))
        assert n_in_test == 9  # round(0.15 * 60) = 9


def test_random_held_out_deterministic_with_fixed_seed():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split_a = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(seed=123))
    split_b = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(seed=123))
    np.testing.assert_array_equal(split_a.train, split_b.train)
    np.testing.assert_array_equal(split_a.validation, split_b.validation)
    np.testing.assert_array_equal(split_a.test, split_b.test)


def test_random_held_out_different_seeds_change_test_selection():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split_a = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(seed=1))
    split_b = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(seed=2))
    # 与 parameter_held_out 不同，test 选择本身随 seed 改变（内插留出，非规则留出）。
    assert not np.array_equal(split_a.test, split_b.test)
    # 但两个 seed 下分层覆盖性都成立。
    assert sorted({angles[i] for i in split_a.test.tolist()}) == sorted(set(angles.tolist()))


def test_random_held_out_validation_disjoint_from_test():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split = build_split(case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(validation_fraction=0.2))
    assert set(split.validation.tolist()).isdisjoint(set(split.test.tolist()))
    # train = 全部 − test − validation。
    assert set(split.train.tolist()) == set(case_ids.tolist()) - set(split.test.tolist()) - set(split.validation.tolist())


def test_random_held_out_preserves_case_ids_not_indices():
    case_ids = np.array([100, 101, 102, 103, 104, 105], dtype=np.int64)
    angles = np.array([0.0, 0.0, 5.0, 5.0, 70.0, 70.0], dtype=np.float64)
    split = build_split(
        case_ids=case_ids,
        incident_angle_deg=angles,
        split=_rh_config(test_fraction=0.5, validation_fraction=0.0),
    )
    assert set(split.train.tolist()) | set(split.validation.tolist()) | set(split.test.tolist()) == {100, 101, 102, 103, 104, 105}


def test_random_held_out_validation_fraction_zero_means_no_validation():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    split = build_split(
        case_ids=case_ids, incident_angle_deg=angles, split=_rh_config(validation_fraction=0.0)
    )
    assert len(split.validation) == 0
    assert set(split.train.tolist()) | set(split.test.tolist()) == set(case_ids.tolist())


def test_random_held_out_rejects_zero_test_fraction():
    case_ids = _v2_case_ids()
    angles = _v2_angles()
    with pytest.raises(ValueError, match="test_fraction"):
        build_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            split=_rh_config(test_fraction=0.0),
        )
