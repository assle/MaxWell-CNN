"""p90 尾部诊断：对 test split 逐 case 算重构总场 relative_field_error（issue #28）。

从已完成的 Training run 目录加载 config + checkpoint，在 test split 上逐 case 计算
``relative_field_error``，输出 CSV（case_id, incident_angle_deg, aperture_um,
wavelength_um, relative_field_error）按 rfe 降序，定位 p90 尾部失效 case 的角度 / 口径
归因。复用 :class:`~maxwell_train.evaluation.Evaluator` 与 checkpoint I/O，不改训练
代码、不改 summary 契约。本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from maxwell_train.checkpoint import (
    load_model_from_checkpoint,
    load_standardizer_from_checkpoint,
)
from maxwell_train.config import load_train_config
from maxwell_train.dataset import HDF5FieldDataset
from maxwell_train.evaluation import Evaluator
from maxwell_train.metrics import relative_field_error_per_case
from maxwell_train.splits import build_split
from maxwell_train.target import scattered_fields
from maxwell_train.train import _materialize_split


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose p90 tail failures: per-case test relative_field_error."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_validation.pt",
        help="Checkpoint filename inside run-dir/checkpoints/ (default: best_validation.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path (default: <run_dir>/test_tail_diagnosis.csv).",
    )
    return parser.parse_args(argv)


def _target_raw_np(fields_np: np.ndarray, incident_np: np.ndarray, prediction_target: str) -> np.ndarray:
    if prediction_target == "scattered":
        return scattered_fields(fields_np, incident_np)
    return np.asarray(fields_np, dtype=np.float32)


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    run_dir: Path = args.run_dir
    checkpoint_path = run_dir / "checkpoints" / args.checkpoint
    output_path: Path = args.output or (run_dir / "test_tail_diagnosis.csv")

    # Load the original source config (verbatim user YAML). config_resolved.yaml
    # serializes dataclass defaults (e.g. masked_physics_residual) that the
    # validator rejects on reload for non-masked-curl runs; config_source.yaml
    # is the exact user-authored config and is always reloadable. training.seed
    # is irrelevant here (the model is loaded from checkpoint; only split.seed --
    # never changed by --seed -- drives the test partition).
    config_path = run_dir / "config_source.yaml"
    if not config_path.is_file():
        config_path = run_dir / "config_resolved.yaml"
    config = load_train_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channels = list(config.inputs.channels)

    with HDF5FieldDataset(config.dataset.path) as dataset:
        case_ids = np.array([dataset[i].case_id for i in range(len(dataset))], dtype=np.int64)
        angles = np.array(
            [dataset[i].incident_angle_deg for i in range(len(dataset))], dtype=np.float64
        )
        geometry_ids = dataset.geometry_ids()
        split = build_split(
            case_ids=case_ids,
            incident_angle_deg=angles,
            geometry_ids=geometry_ids,
            split=config.split,
        )

        (
            test_in,
            test_fields,
            test_eps,
            test_source_x,
            test_incident,
            wavelength_um,
            resolution,
        ) = _materialize_split(dataset, split.test, channels)

        # Build per-case metadata lookup for the test case_ids.
        test_metadata: dict[int, dict[str, float]] = {}
        for cid in split.test:
            row = dataset[int(cid)]
            lens_params = row.params.get("lens_params", {})
            test_metadata[int(cid)] = {
                "incident_angle_deg": row.incident_angle_deg,
                "aperture_um": lens_params.get("aperture_um"),
                "wavelength_um": row.wavelength_um,
            }

    standardizer = load_standardizer_from_checkpoint(checkpoint_path)
    evaluator = Evaluator(
        config=config,
        standardizer=standardizer,
        device=device,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    model = load_model_from_checkpoint(checkpoint_path, device=device)

    # Build test loader with the same layout as training:
    # (inputs, targets_std, epsilon, incident[, mask]).
    targets_std = torch.from_numpy(
        standardizer.transform(
            _target_raw_np(
                test_fields.numpy(), test_incident.numpy(), config.prediction_target
            )
        )
    ).float()
    tensors = [test_in, targets_std, test_eps, test_incident]
    mask = evaluator.build_mask(test_eps, test_source_x)
    if mask is not None:
        tensors.append(mask)
    test_loader = DataLoader(TensorDataset(*tensors), batch_size=config.training.batch_size)

    predictions, targets, _epsilon, _mask, _loss = evaluator.collect_predictions(
        model, test_loader, compute_loss=False
    )
    rfe_per_case = relative_field_error_per_case(predictions, targets)

    rows = []
    for i, cid in enumerate(split.test):
        meta = test_metadata[int(cid)]
        rows.append(
            {
                "case_id": int(cid),
                "incident_angle_deg": meta["incident_angle_deg"],
                "aperture_um": meta["aperture_um"],
                "wavelength_um": meta["wavelength_um"],
                "relative_field_error": float(rfe_per_case[i]),
            }
        )
    rows.sort(key=lambda r: r["relative_field_error"], reverse=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "incident_angle_deg",
        "aperture_um",
        "wavelength_um",
        "relative_field_error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    rfe_vals = np.array([r["relative_field_error"] for r in rows])
    print(f"Diagnosed {len(rows)} test cases from {checkpoint_path.name}")
    print(
        f"  rfe: median={np.median(rfe_vals):.4f}  "
        f"p90={np.percentile(rfe_vals, 90):.4f}  max={np.max(rfe_vals):.4f}"
    )
    print(f"Wrote: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
