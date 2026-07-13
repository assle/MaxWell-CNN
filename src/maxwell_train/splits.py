"""参数留出（parameter-held-out）的 train/validation/test 切分生成。

第一个支持的策略是 ``parameter_held_out``：``incident_angle_deg >=
test_incident_angle_min_deg`` 的样本留作 test（CONTEXT.md: Parameter-held-out
split），其余可训练样本中按确定比例采样出 validation。train/validation/test
互不相交，合并后覆盖全部输入 case id。

固定 seed 下切分结果确定。本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from maxwell_train.config import SplitConfig


@dataclass(frozen=True)
class DatasetSplit:
    """train/validation/test 三个子集的 case id 列表。"""

    train: np.ndarray  # [int]
    validation: np.ndarray  # [int]
    test: np.ndarray  # [int]


def build_parameter_held_out_split(
    *,
    case_ids: np.ndarray,
    incident_angle_deg: np.ndarray,
    test_incident_angle_min_deg: float,
    validation_fraction: float,
    seed: int,
) -> DatasetSplit:
    """构造参数留出切分。

    ``incident_angle_deg >= test_incident_angle_min_deg`` 的样本进入 test；
    其余可训练样本按 ``validation_fraction`` 比例用带 seed 的置换采样出
    validation，剩下的构成 train。返回的是输入的 ``case_ids``（不是位置索引），
    划分为三个不相交子集。
    """
    case_ids = np.asarray(case_ids)
    incident_angle_deg = np.asarray(incident_angle_deg, dtype=np.float64)

    if case_ids.shape[0] != incident_angle_deg.shape[0]:
        raise ValueError(
            f"case_ids and incident_angle_deg must have the same length; "
            f"got {case_ids.shape[0]} and {incident_angle_deg.shape[0]}"
        )
    if not (0.0 <= validation_fraction < 1.0):
        raise ValueError(
            f"validation_fraction must be in [0.0, 1.0); got {validation_fraction}"
        )

    test_mask = incident_angle_deg >= test_incident_angle_min_deg
    test_ids = case_ids[test_mask]
    if len(test_ids) == 0:
        raise ValueError(
            "parameter_held_out produced an empty test set: no case has "
            f"incident_angle_deg >= {test_incident_angle_min_deg}"
        )

    eligible_ids = case_ids[~test_mask]
    if len(eligible_ids) == 0:
        raise ValueError(
            "parameter_held_out produced an empty train set: every case is held "
            f"out for test (threshold {test_incident_angle_min_deg} too low)"
        )

    n_val = int(round(validation_fraction * len(eligible_ids)))
    if n_val == 0:
        train_ids = eligible_ids
        validation_ids = np.array([], dtype=case_ids.dtype)
    else:
        # 对可训练 case id 做确定性洗牌，前 n_val 个作为 validation；
        # 各子集排序以保证输出稳定、可比较。
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(eligible_ids))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        validation_ids = np.sort(eligible_ids[val_idx])
        train_ids = np.sort(eligible_ids[train_idx])

    return DatasetSplit(
        train=np.asarray(train_ids, dtype=case_ids.dtype),
        validation=np.asarray(validation_ids, dtype=case_ids.dtype),
        test=np.sort(np.asarray(test_ids, dtype=case_ids.dtype)),
    )



def build_random_held_out_split(
    *,
    case_ids: np.ndarray,
    incident_angle_deg: np.ndarray,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> DatasetSplit:
    """构造跨全角度的分层随机留出内插切分（issue #31）。

    按 ``incident_angle_deg`` 分层：每个角度值（含 ≥60°）按 ``test_fraction``
    随机留出一部分进入 test，使 test 跨全角度范围、是内插而非外推留出；其余
    （train-eligible）再按 ``validation_fraction`` 随机采样出 validation，剩下的
    构成 train。train/validation/test 互不相交，合并覆盖全部输入 case id。

    固定 seed 下确定可复现。``test_fraction`` 须严格在 (0, 1) 之间；当某角度组
    足够大（n > 1）时，即便 ``round(test_fraction * n)`` 向下取整为 0 也至少留出
    1 个到 test，以保证每个角度值在 test 中有代表。
    """
    case_ids = np.asarray(case_ids)
    incident_angle_deg = np.asarray(incident_angle_deg, dtype=np.float64)

    if case_ids.shape[0] != incident_angle_deg.shape[0]:
        raise ValueError(
            f"case_ids and incident_angle_deg must have the same length; "
            f"got {case_ids.shape[0]} and {incident_angle_deg.shape[0]}"
        )
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(
            f"test_fraction must be in (0.0, 1.0); got {test_fraction}"
        )
    if not (0.0 <= validation_fraction < 1.0):
        raise ValueError(
            f"validation_fraction must be in [0.0, 1.0); got {validation_fraction}"
        )

    rng = np.random.default_rng(seed)
    unique_angles = np.unique(incident_angle_deg)

    test_chunks: list[np.ndarray] = []
    eligible_chunks: list[np.ndarray] = []
    for angle in unique_angles:
        group_ids = case_ids[incident_angle_deg == angle]
        n = len(group_ids)
        n_test = int(round(test_fraction * n))
        if n_test == 0 and n > 1:
            n_test = 1
        if n_test >= n:
            # 至少为 train+val 留 1 个，避免某角度全进 test。
            n_test = max(0, n - 1)
        perm = rng.permutation(n)
        test_chunks.append(group_ids[perm[:n_test]])
        eligible_chunks.append(group_ids[perm[n_test:]])

    test_ids = (
        np.concatenate(test_chunks)
        if any(len(c) > 0 for c in test_chunks)
        else np.array([], dtype=case_ids.dtype)
    )
    eligible = (
        np.concatenate(eligible_chunks)
        if any(len(c) > 0 for c in eligible_chunks)
        else np.array([], dtype=case_ids.dtype)
    )
    if len(eligible) == 0:
        raise ValueError(
            "random_held_out produced an empty train set: test_fraction too large "
            f"({test_fraction}) for the dataset size"
        )

    n_val = int(round(validation_fraction * len(eligible)))
    if n_val == 0:
        train_ids = np.sort(eligible)
        validation_ids = np.array([], dtype=case_ids.dtype)
    else:
        perm2 = rng.permutation(len(eligible))
        validation_ids = np.sort(eligible[perm2[:n_val]])
        train_ids = np.sort(eligible[perm2[n_val:]])

    return DatasetSplit(
        train=np.asarray(train_ids, dtype=case_ids.dtype),
        validation=np.asarray(validation_ids, dtype=case_ids.dtype),
        test=np.sort(np.asarray(test_ids, dtype=case_ids.dtype)),
    )


def build_geometry_held_out_split(
    *,
    case_ids: np.ndarray,
    geometry_ids: np.ndarray,
    test_fraction: float,
    validation_fraction: float,
    seed: int,
) -> DatasetSplit:
    """按完整 geometry_id 划分 train/validation/test（ADR-0019）。

    把唯一的 geometry_id 集合用带 seed 的置换打乱，前 ``test_fraction`` 比例进
    test、再 ``validation_fraction`` 比例进 validation、其余进 train。同一
    geometry_id 不会出现在多个集合。返回的是输入 ``case_ids``（不是位置索引）。
    """
    case_ids = np.asarray(case_ids)
    geometry_ids = np.asarray(geometry_ids)

    if case_ids.shape[0] != geometry_ids.shape[0]:
        raise ValueError(
            f"case_ids and geometry_ids must have the same length; "
            f"got {case_ids.shape[0]} and {geometry_ids.shape[0]}"
        )
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(
            f"test_fraction must be in (0.0, 1.0); got {test_fraction}"
        )
    if not (0.0 <= validation_fraction < 1.0):
        raise ValueError(
            f"validation_fraction must be in [0.0, 1.0); got {validation_fraction}"
        )

    unique_geoms = np.unique(geometry_ids)
    n_geoms = len(unique_geoms)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_geoms)
    shuffled = unique_geoms[perm]

    n_test = int(round(test_fraction * n_geoms))
    if n_test == 0:
        n_test = 1
    if n_test >= n_geoms:
        n_test = max(1, n_geoms - 1)

    n_val = int(round(validation_fraction * n_geoms))
    if n_val >= n_geoms - n_test:
        n_val = max(0, n_geoms - n_test - 1)

    test_geoms = set(shuffled[:n_test].tolist())
    val_geoms = set(shuffled[n_test : n_test + n_val].tolist())
    train_geoms = set(shuffled[n_test + n_val :].tolist())

    train_ids = np.sort(case_ids[np.isin(geometry_ids, list(train_geoms))])
    validation_ids = np.sort(case_ids[np.isin(geometry_ids, list(val_geoms))])
    test_ids = np.sort(case_ids[np.isin(geometry_ids, list(test_geoms))])

    return DatasetSplit(
        train=np.asarray(train_ids, dtype=case_ids.dtype),
        validation=np.asarray(validation_ids, dtype=case_ids.dtype),
        test=np.asarray(test_ids, dtype=case_ids.dtype),
    )


def build_split(
    *,
    case_ids: np.ndarray,
    incident_angle_deg: np.ndarray | None = None,
    geometry_ids: np.ndarray | None = None,
    split: SplitConfig,
) -> DatasetSplit:
    """按 ``split.strategy`` 分派到具体的切分构造器。"""
    if split.strategy == "geometry_held_out":
        if geometry_ids is None:
            raise ValueError("geometry_held_out split requires geometry_ids")
        return build_geometry_held_out_split(
            case_ids=case_ids,
            geometry_ids=geometry_ids,
            test_fraction=split.test_fraction,
            validation_fraction=split.validation_fraction,
            seed=split.seed,
        )
    if split.strategy == "parameter_held_out":
        if incident_angle_deg is None:
            raise ValueError("parameter_held_out split requires incident_angle_deg")
        return build_parameter_held_out_split(
            case_ids=case_ids,
            incident_angle_deg=incident_angle_deg,
            test_incident_angle_min_deg=split.test_incident_angle_min_deg,
            validation_fraction=split.validation_fraction,
            seed=split.seed,
        )
    if split.strategy == "random_held_out":
        if incident_angle_deg is None:
            raise ValueError("random_held_out split requires incident_angle_deg")
        return build_random_held_out_split(
            case_ids=case_ids,
            incident_angle_deg=incident_angle_deg,
            test_fraction=split.test_fraction,
            validation_fraction=split.validation_fraction,
            seed=split.seed,
        )
    raise ValueError(
        f"unsupported split strategy {split.strategy!r}; "
        "supported: ['parameter_held_out', 'random_held_out', 'geometry_held_out']"
    )
