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


def build_split(
    *,
    case_ids: np.ndarray,
    incident_angle_deg: np.ndarray,
    split: SplitConfig,
) -> DatasetSplit:
    """按 ``split.strategy`` 分派到具体的切分构造器。"""
    if split.strategy != "parameter_held_out":
        raise ValueError(
            f"unsupported split strategy {split.strategy!r}; "
            "supported: ['parameter_held_out']"
        )
    return build_parameter_held_out_split(
        case_ids=case_ids,
        incident_angle_deg=incident_angle_deg,
        test_incident_angle_min_deg=split.test_incident_angle_min_deg,
        validation_fraction=split.validation_fraction,
        seed=split.seed,
    )
