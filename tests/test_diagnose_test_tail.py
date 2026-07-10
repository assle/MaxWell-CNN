from __future__ import annotations

import csv
import json
from pathlib import Path
from textwrap import dedent, indent as textwrap_indent

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skips when PyTorch is absent

from maxwell_train import diagnose_test_tail  # noqa: E402
from maxwell_train import train as train_module  # noqa: E402

FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def _write_fixture(path: Path, *, n_cases: int = 8, ny: int = 12, nx: int = 16) -> None:
    """Write a tiny HDF5 file matching the real FDTD dataset schema."""
    rng = np.random.default_rng(0)
    angles = np.array([0.0, 5.0, 70.0, 10.0, 65.0, 15.0, 20.0, 25.0], dtype=np.float32)
    angles = np.resize(angles, n_cases)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("case_id", data=np.arange(n_cases, dtype=np.int64))
        h5.create_dataset("epsilon", data=rng.random((n_cases, ny, nx)).astype(np.float32))
        h5.create_dataset("fields", data=rng.random((n_cases, 6, ny, nx)).astype(np.float32))
        h5.create_dataset("wavelength_um", data=np.full(n_cases, 1.0, dtype=np.float32))
        h5.create_dataset("incident_angle_deg", data=angles)
        lens_params = {
            "aperture_um": np.full(n_cases, 4.0, dtype=np.float32),
            "lens_type": np.asarray(
                ["symmetric_biconvex"] * n_cases, dtype=h5py.string_dtype(encoding="utf-8")
            ),
        }
        sim_params = {
            "domain_size_x_um": np.full(n_cases, 12.0, dtype=np.float32),
            "domain_size_y_um": np.full(n_cases, 8.0, dtype=np.float32),
            "resolution": np.full(n_cases, 20, dtype=np.int32),
            "pml_thickness_um": np.full(n_cases, 1.0, dtype=np.float32),
            "simulation_time": np.full(n_cases, 200.0, dtype=np.float32),
            "source_position_x_um": np.full(n_cases, -4.5, dtype=np.float32),
            "source_position_y_um": np.zeros(n_cases, dtype=np.float32),
            "monitor_type": np.asarray(
                ["full_domain"] * n_cases, dtype=h5py.string_dtype(encoding="utf-8")
            ),
        }
        material_params = {
            "epsilon_air": np.full(n_cases, 1.0, dtype=np.float32),
            "epsilon_lens": np.full(n_cases, 2.25, dtype=np.float32),
        }
        for name, params in (
            ("lens_params", lens_params),
            ("simulation_params", sim_params),
            ("material_params", material_params),
        ):
            group = h5.create_group(name)
            for key, value in params.items():
                group.create_dataset(key, data=value)
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        h5.attrs["coordinate_unit"] = "um"
        h5.attrs["backend"] = "meep"
        h5.attrs["simulation_dim"] = "2D"
        h5.attrs["polarization"] = "TMz"


def _write_config(
    path: Path,
    *,
    dataset_path: str,
    run_root: str,
    run_label: str = "test_run",
    prediction_target: str = "total",
    physics_loss: str | None = None,
    lambda_physics: float = 0.0,
    epochs: int = 1,
) -> None:
    loss_parts = ["lambda_data: 1.0", f"lambda_physics: {lambda_physics}"]
    if physics_loss is not None:
        loss_parts.append(f"physics_loss: {physics_loss}")
    if physics_loss == "masked_curl":
        loss_parts.extend(
            [
                "masked_physics_residual:",
                "  edge_exclusion_um: 0.0",
                "  source_exclusion_um: 0.0",
                "  interface_exclusion_um: 0.0",
            ]
        )
    loss_lines = "\n".join(loss_parts)
    text = dedent(
        f"""
            dataset:
              path: {dataset_path}

            prediction_target: {prediction_target}

            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.25
              seed: 42

            inputs:
              channels:
                - epsilon
                - wavelength
                - sin_incident_angle
                - cos_incident_angle
                - incident_ez_real
                - incident_ez_imag

            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 4
              depth: 2

            training:
              batch_size: 2
              learning_rate: 0.001
              epochs: {epochs}
              seed: 42

            loss:
            __LOSS_BLOCK__

            outputs:
              run_root: {run_root}
              run_label: {run_label}
              plot: false
              dataset_hash: false
            """
    )
    text = text.replace("__LOSS_BLOCK__", textwrap_indent(loss_lines, "  "))
    path.write_text(text, encoding="utf-8")


def _run_training(tmp_path: Path, **kwargs) -> Path:
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root), **kwargs)
    train_module.main(["--config", str(config_path)])
    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def test_diagnose_test_tail_outputs_per_case_rfe_csv(tmp_path: Path):
    """issue #28: p90 诊断脚本对 test split 逐 case 输出 relative_field_error CSV，
    含 case 元数据（角度 / 口径 / 波长），按 rfe 降序。"""
    run_dir = _run_training(
        tmp_path,
        prediction_target="scattered",
        physics_loss="masked_curl",
        lambda_physics=1.0e-4,
        epochs=1,
    )

    output_csv = tmp_path / "diagnosis.csv"
    result = diagnose_test_tail.main(
        ["--run-dir", str(run_dir), "--output", str(output_csv)]
    )
    assert result == output_csv
    assert output_csv.is_file()

    with output_csv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    # Test split = cases with angle >= 60: {65, 70} degrees -> 2 cases.
    assert len(rows) == 2
    expected_cols = {
        "case_id",
        "incident_angle_deg",
        "aperture_um",
        "wavelength_um",
        "relative_field_error",
    }
    assert set(rows[0].keys()) == expected_cols

    for row in rows:
        assert float(row["incident_angle_deg"]) >= 60.0
        assert float(row["aperture_um"]) == pytest.approx(4.0)
        assert float(row["wavelength_um"]) == pytest.approx(1.0)
        assert float(row["relative_field_error"]) >= 0.0

    # Sorted by relative_field_error descending.
    rfes = [float(r["relative_field_error"]) for r in rows]
    assert rfes == sorted(rfes, reverse=True)


def test_diagnose_test_tail_default_output_path(tmp_path: Path):
    """issue #28: 不指定 --output 时 CSV 写入 run 目录。"""
    run_dir = _run_training(tmp_path, epochs=1)

    diagnose_test_tail.main(["--run-dir", str(run_dir)])

    default_csv = run_dir / "test_tail_diagnosis.csv"
    assert default_csv.is_file()
    with default_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def test_diagnose_test_tail_rfe_matches_summary_test_median(tmp_path: Path):
    """issue #28: 诊断脚本的 per-case rfe 中位数与 summary.json 的 test median 一致
    （同一 checkpoint、同一 test split、同一评估路径）。"""
    run_dir = _run_training(
        tmp_path,
        prediction_target="scattered",
        physics_loss="masked_curl",
        lambda_physics=1.0e-4,
        epochs=1,
    )

    output_csv = tmp_path / "diagnosis.csv"
    diagnose_test_tail.main(["--run-dir", str(run_dir), "--output", str(output_csv)])

    with output_csv.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rfe_median = float(np.median([float(r["relative_field_error"]) for r in rows]))

    summary = json.loads((run_dir / "summary.json").read_text())
    summary_test_median = summary["best_validation"]["test"]["relative_field_error_median"]

    assert rfe_median == pytest.approx(summary_test_median, rel=1e-4)
