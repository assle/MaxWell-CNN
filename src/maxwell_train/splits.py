"""Parameter-held-out train/validation/test split generation.

The first supported strategy is ``parameter_held_out``: cases whose
``incident_angle_deg >= test_incident_angle_min_deg`` are held out for test
(CONTEXT.md: Parameter-held-out split), and a deterministic fraction of the
remaining train-eligible rows is sampled for validation. Train/validation/test
are disjoint and together cover every input case id.

Split generation is deterministic for a fixed seed. This module must not import
the Meep backend (ADR-0005).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from maxwell_train.config import SplitConfig


@dataclass(frozen=True)
class DatasetSplit:
    """Case-id lists for the train, validation, and test subsets."""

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
    """Build a parameter-held-out split.

    Cases with ``incident_angle_deg >= test_incident_angle_min_deg`` go to test.
    A fraction ``validation_fraction`` of the remaining (train-eligible) cases is
    sampled for validation using a seeded permutation; the rest form the train
    set. Returns the input ``case_ids`` (not positional indices) partitioned into
    the three disjoint subsets.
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
        # Deterministic shuffle of the eligible case ids, then take the first
        # n_val for validation. Sort each subset for stable, comparable output.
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
    """Dispatch on ``split.strategy`` to the concrete split builder."""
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
