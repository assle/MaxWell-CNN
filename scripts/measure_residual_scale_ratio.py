"""量化 masked_curl 与 masked_ez_wave 物理残差的数值尺度比（issue #32）。

在同一批 ground-truth 总场、同一 clean-interior 掩膜上分别计算两种残差，
给出尺度比与 scale-matched lambda（使 D2 物理/data 比回到 baseline 的 ~3%）。

用法::

    PYTHONPATH=src python -m scripts.measure_residual_scale_ratio \
        --config configs/train_unet_ezfaraday_scattered_lmasked_ezwave_1e-4_v2_100ep_coslrsched_rh.yaml

复用 :class:`~maxwell_train.evaluation.Evaluator` 的掩膜构造与
:mod:`maxwell_train.physics` 的残差函数，不改训练代码。本模块不得 import Meep 后端。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from maxwell_train.config import load_train_config
from maxwell_train.dataset import HDF5FieldDataset
from maxwell_train.physics import masked_ez_wave_residual, masked_maxwell_curl_residual
from maxwell_train.splits import build_split
from maxwell_train.train import _materialize_split


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure masked_curl vs masked_ez_wave residual scale ratio."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="ezfaraday config (for split/mask/wavelength/resolution).",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Max cases to measure (0 = all test cases).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_train_config(args.config)
    channels = list(config.inputs.channels)

    with HDF5FieldDataset(config.dataset.path) as dataset:
        case_ids = dataset.case_ids().astype(np.int64)
        angles = dataset.incident_angles().astype(np.float64)
        split = build_split(
            case_ids=case_ids, incident_angle_deg=angles, split=config.split
        )
        rows_by_case_id = {row.case_id: row for row in dataset.read_all_rows()}

        # 用 test split（与 D1/D2 同一 test 集）测残差尺度。
        test_case_ids = split.test
        if args.max_cases > 0:
            test_case_ids = test_case_ids[: args.max_cases]

        inputs, fields_raw, epsilon, source_x, incident, wavelength_um, resolution = (
            _materialize_split(rows_by_case_id, test_case_ids, channels)
        )
        del rows_by_case_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"wavelength_um: {wavelength_um}, resolution: {resolution}")
    print(f"test cases: {len(test_case_ids)}")

    from maxwell_train.evaluation import Evaluator
    from maxwell_train.fields import EZ_FIELD_COMPONENT_ORDER
    from maxwell_train.standardization import FieldChannelStandardizer
    from maxwell_train.target import scattered_fields

    # 标准化器不是测量所必须的——残差在 raw 总场上算。但 build_mask 需要 Evaluator。
    # 用最小标准化器（scatterd 6ch，不影响 mask 构造）。
    sc_np = scattered_fields(fields_raw.numpy(), incident.numpy())
    standardizer = FieldChannelStandardizer.fit(
        sc_np, field_component_order=None
    )
    evaluator = Evaluator(
        config=config,
        standardizer=standardizer,
        device=device,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )

    # 总场 = FDTD 原始导出场（6 通道）。curl 残差与 wave 残差都在此场上算。
    # wave 残差只用 Ez 通道（索引 4,5），与 reconstruct_total_from_ez 的 Ez 一致。
    total_fields = fields_raw.to(device).float()  # [N, 6, Ny, Nx]
    eps = epsilon.to(device).float()  # [N, 1, Ny, Nx]
    eps_sq = eps[:, 0]  # [N, Ny, Nx]

    mask = evaluator.build_mask(eps, source_x.to(device))  # [N, Ny, Nx] or None
    if mask is None:
        raise RuntimeError("config does not produce a clean-interior mask")
    mask = mask.to(device)

    batch = 16
    curl_vals = []
    wave_vals = []
    n = total_fields.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch):
            sl = slice(i, min(i + batch, n))
            f = total_fields[sl]
            e = eps_sq[sl]
            m = mask[sl]
            curl_r = masked_maxwell_curl_residual(
                f, epsilon=e, wavelength_um=wavelength_um,
                resolution=resolution, mask=m,
            )
            wave_r = masked_ez_wave_residual(
                f, epsilon=e, wavelength_um=wavelength_um,
                resolution=resolution, mask=m,
            )
            curl_vals.append(curl_r.cpu().numpy())
            wave_vals.append(wave_r.cpu().numpy())

    curl_arr = np.concatenate(curl_vals)
    wave_arr = np.concatenate(wave_vals)

    curl_mean = float(curl_arr.mean())
    wave_mean = float(wave_arr.mean())
    ratio = wave_mean / curl_mean if curl_mean > 0 else float("inf")
    lambda_old = float(config.loss.lambda_physics)
    lambda_matched = lambda_old / ratio

    # 物理/data 比：用 D1 的 data 项（~0.0035）与 D2 的 data 项（~0.0030）做参考。
    # scale-matched 使 D2 物理/data ≈ D1 的 ~3%。
    result = {
        "config": str(args.config),
        "split_strategy": config.split.strategy,
        "test_cases": int(n),
        "wavelength_um": float(wavelength_um),
        "resolution": int(resolution),
        "masked_curl_residual_mean": curl_mean,
        "masked_curl_residual_std": float(curl_arr.std()),
        "masked_ez_wave_residual_mean": wave_mean,
        "masked_ez_wave_residual_std": float(wave_arr.std()),
        "scale_ratio_wave_over_curl": ratio,
        "lambda_physics_old": lambda_old,
        "lambda_physics_matched": lambda_matched,
        "note": (
            "lambda_matched = lambda_old / scale_ratio, 使 D2 物理/data 比"
            " 回到 D1 baseline 的 ~3%（curl ~1.31*1e-4/0.0035 ≈ 3.7%）"
        ),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print()
    print(f"尺度比 (wave/curl) = {ratio:.2f}")
    print(f"scale-matched λ = {lambda_old:.1e} / {ratio:.1f} = {lambda_matched:.2e}")


if __name__ == "__main__":
    main()
