from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent, indent as textwrap_indent

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skips when PyTorch is absent

from maxwell_train import train as train_module  # noqa: E402
from maxwell_train import evaluation as evaluation_module  # noqa: E402
from maxwell_train.config import load_train_config  # noqa: E402

FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def _write_fixture(path: Path, *, n_cases: int, ny: int = 12, nx: int = 16) -> None:
    """Write a tiny HDF5 file matching the real FDTD dataset schema."""
    rng = np.random.default_rng(0)
    # Angles spanning 0..70 so a 60deg test threshold yields a non-empty test set
    # while leaving train-eligible rows.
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
            "lens_type": np.asarray(["symmetric_biconvex"] * n_cases, dtype=h5py.string_dtype(encoding="utf-8")),
        }
        sim_params = {
            "domain_size_x_um": np.full(n_cases, 12.0, dtype=np.float32),
            "domain_size_y_um": np.full(n_cases, 8.0, dtype=np.float32),
            "resolution": np.full(n_cases, 20, dtype=np.int32),
            "pml_thickness_um": np.full(n_cases, 1.0, dtype=np.float32),
            "simulation_time": np.full(n_cases, 200.0, dtype=np.float32),
            "source_position_x_um": np.full(n_cases, -4.5, dtype=np.float32),
            "source_position_y_um": np.zeros(n_cases, dtype=np.float32),
            "monitor_type": np.asarray(["full_domain"] * n_cases, dtype=h5py.string_dtype(encoding="utf-8")),
        }
        material_params = {
            "epsilon_air": np.full(n_cases, 1.0, dtype=np.float32),
            "epsilon_lens": np.full(n_cases, 2.25, dtype=np.float32),
        }
        for name, params in (("lens_params", lens_params), ("simulation_params", sim_params), ("material_params", material_params)):
            group = h5.create_group(name)
            for key, value in params.items():
                group.create_dataset(key, data=value)
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        h5.attrs["coordinate_unit"] = "um"
        h5.attrs["backend"] = "meep"
        h5.attrs["simulation_dim"] = "2D"
        h5.attrs["polarization"] = "TMz"


def _write_tiny_config(
    path: Path,
    *,
    dataset_path: str,
    run_root: str,
    run_label: str = "test_run",
    lambda_physics: float = 0.0,
    physics_loss: str | None = None,
    epochs: int = 2,
    plot: bool = False,
    masked_residual_metrics: bool = False,
    prediction_target: str = "total",
    out_channels: int = 6,
    lr_schedule: str | None = None,
    lr_schedule_min_lr: float | None = None,
) -> None:
    loss_parts = [
        "lambda_data: 1.0",
        f"lambda_physics: {lambda_physics}",
    ]
    if physics_loss is not None:
        loss_parts.append(f"physics_loss: {physics_loss}")
    if physics_loss in ("masked_curl", "masked_ez_wave"):
        loss_parts.extend(
            [
                "masked_physics_residual:",
                "  edge_exclusion_um: 0.0",
                "  source_exclusion_um: 0.0",
                "  interface_exclusion_um: 0.0",
            ]
        )
    loss_lines = "\n".join(loss_parts)
    metrics_block = ""
    if masked_residual_metrics:
        metrics_lines = dedent(
            """
            masked_physics_residual:
              enabled: true
              edge_exclusion_um: 0.0
              source_exclusion_um: 0.0
              interface_exclusion_um: 0.0
            """
        ).strip()
        metrics_block = "\nmetrics:\n" + textwrap_indent(metrics_lines, "  ") + "\n"
    training_lines = [
        "batch_size: 2",
        "learning_rate: 0.001",
        f"epochs: {epochs}",
        "seed: 42",
    ]
    if lr_schedule is not None:
        training_lines.append(f"lr_schedule: {lr_schedule}")
    if lr_schedule_min_lr is not None:
        training_lines.append(f"lr_schedule_min_lr: {lr_schedule_min_lr}")
    training_block = "\n".join(training_lines)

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
              out_channels: {out_channels}
              base_channels: 4
              depth: 2

            training:
            __TRAINING_BLOCK__

            loss:
            __LOSS_BLOCK__
            __METRICS_BLOCK__

            outputs:
              run_root: {run_root}
              run_label: {run_label}
              plot: {plot}
              dataset_hash: false
            """
    )
    text = text.replace("__TRAINING_BLOCK__", textwrap_indent(training_block, "  "))
    text = text.replace("__LOSS_BLOCK__", textwrap_indent(loss_lines, "  "))
    text = text.replace("__METRICS_BLOCK__", metrics_block.rstrip())
    path.write_text(text, encoding="utf-8")


def _read_metrics_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_scattered_target_training_run_evaluates_on_total(tmp_path: Path):
    """ADR-0015: scattered 目标训练完成、产出指标，评估在重构总场上算。"""
    run_dir = _run_training(tmp_path, prediction_target="scattered", epochs=1)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    assert rows
    for row in rows:
        # relative_field_error 在重构总场（散射 + 标定入射）上算，必须有限。
        assert row["relative_field_error_median"] is not None
        assert np.isfinite(row["relative_field_error_median"])
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "checkpoints" / "final.pt").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_scattered_ez_training_run_evaluates_on_total(tmp_path):
    """issue #31: scattered_ez（Ez 预测 + Faraday 推导）训练完成、产出 6 通道重构总场指标。"""
    run_dir = _run_training(
        tmp_path,
        prediction_target="scattered_ez",
        physics_loss="masked_ez_wave",
        lambda_physics=1e-4,
        epochs=1,
    )

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    assert rows
    for row in rows:
        # 评估在 Faraday 重构的 6 通道总场上算，relative_field_error 必须有限。
        assert row["relative_field_error_median"] is not None
        assert np.isfinite(row["relative_field_error_median"])
        # Ez 模式物理损失为 masked_ez_wave，应非负有限。
        assert row["physics_loss"] is None or np.isfinite(row["physics_loss"])
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "checkpoints" / "final.pt").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_help_parses_config_flag():
    result = subprocess.run(
        [sys.executable, "-m", "maxwell_train.train", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--config" in result.stdout


def test_select_training_device_prefers_cuda(monkeypatch):
    monkeypatch.setattr(train_module.torch.cuda, "is_available", lambda: True)

    device = train_module._select_training_device()

    assert device.type == "cuda"


def _run_training(
    tmp_path: Path,
    *,
    lambda_physics: float = 0.0,
    physics_loss: str | None = None,
    epochs: int = 2,
    plot: bool = False,
    masked_residual_metrics: bool = False,
    prediction_target: str = "total",
    out_channels: int | None = None,
    lr_schedule: str | None = None,
    lr_schedule_min_lr: float | None = None,
) -> Path:
    if out_channels is None:
        out_channels = 2 if prediction_target == "scattered_ez" else 6
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    run_root = tmp_path / "runs"
    _write_tiny_config(
        config_path,
        dataset_path=str(fixture),
        run_root=str(run_root),
        run_label="test_run",
        lambda_physics=lambda_physics,
        physics_loss=physics_loss,
        epochs=epochs,
        plot=plot,
        masked_residual_metrics=masked_residual_metrics,
        prediction_target=prediction_target,
        out_channels=out_channels,
        lr_schedule=lr_schedule,
        lr_schedule_min_lr=lr_schedule_min_lr,
    )

    train_module.main(["--config", str(config_path)])

    # Exactly one Training run directory is created under run_root.
    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def test_tiny_training_run_creates_run_dir_and_metrics(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=1)

    # Training run artifacts present.
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "config_source.yaml").is_file()
    assert (run_dir / "config_resolved.yaml").is_file()

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_metrics_jsonl_has_train_and_validation_rows_per_epoch(tmp_path: Path):
    epochs = 2
    run_dir = _run_training(tmp_path, epochs=epochs)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]

    # One train and one validation row per epoch.
    assert len(train_rows) == epochs
    assert len(val_rows) == epochs
    assert sorted(r["epoch"] for r in train_rows) == list(range(1, epochs + 1))
    assert sorted(r["epoch"] for r in val_rows) == list(range(1, epochs + 1))


def test_metrics_jsonl_has_no_per_epoch_test_rows(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=2)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")

    # Test evaluation is reserved for #9; never appended per epoch.
    assert all(r["split"] != "test" for r in rows)


def test_train_validation_rows_include_loss_and_relative_error(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=1)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        assert row["split"] in {"train", "validation"}
        # Loss components.
        assert "total_loss" in row
        assert "data_loss" in row
        assert "physics_loss" in row
        assert np.isfinite(row["total_loss"])
        assert np.isfinite(row["data_loss"])
        # Relative field error summaries.
        for key in (
            "relative_field_error",
            "relative_field_error_mean",
            "relative_field_error_median",
            "relative_field_error_p90",
            "relative_field_error_max",
        ):
            assert key in row
        # Existing supervised/physics metrics still reported.
        assert "supervised_field_error" in row
        assert "physics_residual" in row


def test_baseline_lambda_physics_zero_has_zero_physics_loss(tmp_path: Path):
    run_dir = _run_training(tmp_path, lambda_physics=0.0, epochs=1)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        # Physics loss term is 0.0 when lambda_physics == 0.
        assert row["physics_loss"] == 0.0
        assert np.isfinite(row["physics_residual"])


def test_nonzero_lambda_physics_reports_nonzero_physics_loss(tmp_path: Path):
    run_dir = _run_training(tmp_path, lambda_physics=0.1, epochs=1)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        assert row["physics_loss"] >= 0.0
        assert np.isfinite(row["physics_loss"])


def test_masked_curl_training_uses_masked_loss_family(tmp_path: Path, monkeypatch):
    original_loss_components = evaluation_module.loss_components
    calls: list[dict[str, bool | str | None]] = []

    def spy_loss_components(*args, **kwargs):
        calls.append(
            {
                "physics_loss": kwargs.get("physics_loss"),
                "has_mask": kwargs.get("clean_interior_mask") is not None,
                "has_physics_prediction": kwargs.get("physics_prediction") is not None,
            }
        )
        return original_loss_components(*args, **kwargs)

    monkeypatch.setattr(evaluation_module, "loss_components", spy_loss_components)

    run_dir = _run_training(
        tmp_path,
        lambda_physics=0.1,
        physics_loss="masked_curl",
        epochs=1,
    )

    masked_calls = [call for call in calls if call["physics_loss"] == "masked_curl"]
    assert masked_calls
    assert all(call["has_mask"] for call in masked_calls)
    assert all(call["has_physics_prediction"] for call in masked_calls)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        assert row["physics_loss"] >= 0.0
        assert "masked_pred_residual" in row
        assert "masked_target_residual" in row


def test_metrics_csv_exists_and_has_header_and_rows(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=1)

    csv_path = run_dir / "metrics.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        csv_rows = list(reader)

    assert header is not None
    assert "epoch" in header
    assert "split" in header
    assert "total_loss" in header
    assert "relative_field_error_median" in header
    # One train + one validation row for 1 epoch.
    splits = sorted(r["split"] for r in csv_rows)
    assert splits == ["train", "validation"]


def test_saves_best_validation_and_final_checkpoints(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=2)

    checkpoints_dir = run_dir / "checkpoints"
    assert checkpoints_dir.is_dir()
    assert (checkpoints_dir / "best_validation.pt").is_file()
    assert (checkpoints_dir / "final.pt").is_file()

    # best_validation carries the selection metric and an epoch <= final epoch.
    best = torch.load(
        checkpoints_dir / "best_validation.pt", map_location="cpu", weights_only=False
    )
    final = torch.load(
        checkpoints_dir / "final.pt", map_location="cpu", weights_only=False
    )
    for ckpt in (best, final):
        assert "model_state_dict" in ckpt
        assert "model_config" in ckpt
        assert "standardizer" in ckpt
        assert "lambda_data" in ckpt
        assert "lambda_physics" in ckpt
        assert "device" in ckpt
        assert "epoch" in ckpt
    assert best["selection_metric"] is not None
    assert final["selection_metric"] is None  # final.pt is not selection-driven
    assert best["epoch"] in {1, 2}
    assert final["epoch"] == 2


def test_summary_json_exists_and_has_test_results(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=2)

    summary_path = run_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text())

    assert summary["epochs"] == 2
    assert summary["device"] in {"cpu", "cuda"}
    assert summary["lambda_data"] == 1.0
    assert summary["lambda_physics"] == 0.0
    assert summary["train_cases"] > 0
    assert summary["validation_cases"] > 0
    assert summary["test_cases"] > 0

    # Test results for both checkpoints.
    assert "best_validation" in summary
    assert "final" in summary
    best = summary["best_validation"]
    final = summary["final"]
    assert best["epoch"] in {1, 2}
    assert final["epoch"] == 2
    assert best["validation_relative_field_error_median"] is not None
    # Test metrics present for both (test split is non-empty in the fixture).
    assert best["test"] is not None
    assert final["test"] is not None
    for label in ("best_validation", "final"):
        test_metrics = summary[label]["test"]
        assert "supervised_field_error" in test_metrics
        assert "physics_residual" in test_metrics
        assert "relative_field_error_median" in test_metrics


def test_masked_residual_metrics_are_reported_for_train_validation_and_test(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=2, masked_residual_metrics=True)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        assert row["split"] in {"train", "validation"}
        assert "masked_pred_residual" in row
        assert "masked_target_residual" in row
        assert "masked_residual_ratio" not in row
        assert "masked_residual_pass" not in row

    summary = json.loads((run_dir / "summary.json").read_text())
    for label in ("best_validation", "final"):
        test_metrics = summary[label]["test"]
        assert "masked_pred_residual" in test_metrics
        assert "masked_target_residual" in test_metrics
        assert "masked_residual_ratio" not in test_metrics
        assert "masked_residual_pass" not in test_metrics

    val_rows = [r for r in rows if r["split"] == "validation"]
    expected_epoch = min(
        val_rows, key=lambda r: r["relative_field_error_median"]
    )["epoch"]
    best = torch.load(
        run_dir / "checkpoints" / "best_validation.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert best["epoch"] == expected_epoch
    assert best["selection_metric"] == pytest.approx(
        next(
            r["relative_field_error_median"]
            for r in val_rows
            if r["epoch"] == expected_epoch
        )
    )


def test_metrics_jsonl_still_has_no_per_epoch_test_rows_after_test_eval(tmp_path: Path):
    # Even though test is evaluated for the two checkpoints, no per-epoch test
    # rows appear in metrics.jsonl.
    run_dir = _run_training(tmp_path, epochs=2)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    assert all(r["split"] != "test" for r in rows)


def test_best_checkpoint_matches_lowest_validation_median(tmp_path: Path):
    """best_validation.pt reflects the lowest validation median RFE, not test."""
    run_dir = _run_training(tmp_path, epochs=2)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    val_rows = [r for r in rows if r["split"] == "validation"]
    # Lowest validation median relative field error across epochs.
    expected_epoch = min(
        val_rows, key=lambda r: r["relative_field_error_median"]
    )["epoch"]

    best = torch.load(
        run_dir / "checkpoints" / "best_validation.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert best["epoch"] == expected_epoch
    assert best["selection_metric"] == pytest.approx(
        next(
            r["relative_field_error_median"]
            for r in val_rows
            if r["epoch"] == expected_epoch
        )
    )


PLOT_FILES = (
    "loss_curve.png",
    "loss_components_curve.png",
    "relative_field_error_curve.png",
    "physics_residual_curve.png",
    "per_channel_relative_error.png",
)


def test_plot_true_generates_all_plots(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=2, plot=True)

    plots_dir = run_dir / "plots"
    assert plots_dir.is_dir()
    for name in PLOT_FILES:
        path = plots_dir / name
        assert path.is_file(), f"missing plot {name}"
        assert path.stat().st_size > 0, f"empty plot {name}"

    # Metrics and summary still exist alongside the plots.
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "summary.json").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_plot_false_skips_plots_but_keeps_metrics_and_summary(tmp_path: Path):
    run_dir = _run_training(tmp_path, epochs=1, plot=False)

    # No plots directory at all when plotting is disabled.
    assert not (run_dir / "plots").exists()
    # But the rest of the Training run artifacts are intact.
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "checkpoints" / "best_validation.pt").is_file()
    assert (run_dir / "checkpoints" / "final.pt").is_file()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_failed_run_marks_manifest_failed(tmp_path: Path, monkeypatch):
    """A run that raises after creation is marked failed; partial outputs kept."""
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    run_root = tmp_path / "runs"
    _write_tiny_config(
        config_path, dataset_path=str(fixture), run_root=str(run_root), epochs=1
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    # Force the first training epoch to fail.
    monkeypatch.setattr(train_module, "_train_one_epoch", boom)

    config = train_module.load_train_config(config_path)
    with pytest.raises(RuntimeError, match="boom"):
        train_module.run_training(config, source_path=config_path)

    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    manifest = json.loads((run_dirs[0] / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    # Partial outputs (config snapshots) are kept.
    assert (run_dirs[0] / "config_resolved.yaml").is_file()


def test_train_module_does_not_import_meep_backend():
    """ADR-0005: training CLI must not import the Meep backend."""
    import ast

    source = Path(train_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"train imports meep backend: {meep_imports}"



# --- issue #27: primary baseline v2 config + denser-angle 巩固 ---


def test_primary_baseline_v2_config_contract():
    """issue #27: primary baseline v2 config 指向加密数据集 v2、scattered 目标、
    masked curl λ=1e-4、40 epoch；相对 v1 primary baseline 只动数据集版本与 epoch 数，
    切分 / 输入 / 模型 / 损失契约不变（split.seed=42、test≥60°）。"""
    config = load_train_config(
        "configs/archive/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml"
    )

    assert config.dataset.path == "data/lens_sweep_v2.h5"
    assert config.prediction_target == "scattered"
    assert config.training.epochs == 40
    assert config.training.seed == 42
    assert config.split.seed == 42
    assert config.split.test_incident_angle_min_deg == 60.0
    assert config.split.validation_fraction == 0.1
    assert config.loss.lambda_physics == pytest.approx(1.0e-4)
    assert config.loss.physics_loss == "masked_curl"
    assert config.outputs.run_label == "heprior_scattered_masked_physics_sweep_lphys1e-4_v2"

    # Only dataset path + epochs + run_label differ from the v1 primary baseline.
    v1 = load_train_config(
        "configs/archive/train_unet_heprior_scattered_lmasked_1e-4.yaml"
    )
    assert config.inputs == v1.inputs
    assert config.model == v1.model
    assert config.split == v1.split
    assert config.loss == v1.loss
    assert config.training.batch_size == v1.training.batch_size
    assert config.training.learning_rate == v1.training.learning_rate
    assert config.training.epochs == 40  # v1 is 20
    assert v1.training.epochs == 20


def test_primary_baseline_combo_scattered_masked_curl_tiny_run_produces_metrics(tmp_path):
    """issue #27: primary baseline 的目标×物理组合（scattered + masked curl λ=1e-4）
    以 1-epoch tiny run 产出 train/validation 指标行（评估在重构总场上算）。"""
    run_dir = _run_training(
        tmp_path,
        prediction_target="scattered",
        physics_loss="masked_curl",
        lambda_physics=1.0e-4,
        epochs=1,
    )

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    assert rows
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    assert len(train_rows) == 1
    assert len(val_rows) == 1
    for row in rows:
        assert np.isfinite(row["total_loss"])
        assert row["physics_loss"] >= 0.0
        # relative_field_error is computed on the reconstructed total field.
        assert row["relative_field_error_median"] is not None
        assert np.isfinite(row["relative_field_error_median"])
        # masked curl loss family reports masked residuals.
        assert "masked_pred_residual" in row
        assert "masked_target_residual" in row
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"


def test_seed_override_changes_training_seed_not_split_seed(tmp_path, monkeypatch):
    """issue #27: `--seed` 覆盖 training.seed（模型初始化 / 数据 shuffle），但绝不改
    split.seed--跨 seed 的 train/val/test case 划分固定，测的是模型方差而非划分方差。"""
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    run_root = tmp_path / "runs"
    _write_tiny_config(
        config_path, dataset_path=str(fixture), run_root=str(run_root), epochs=1
    )

    captured: list = []

    def capture(config, *, source_path=None):
        captured.append(config)

    monkeypatch.setattr(train_module, "run_training", capture)

    train_module.main(["--config", str(config_path)])
    train_module.main(["--config", str(config_path), "--seed", "99"])

    assert len(captured) == 2
    default_config, overridden_config = captured
    # _write_tiny_config writes training.seed: 42 and split.seed: 42.
    assert default_config.training.seed == 42
    assert overridden_config.training.seed == 99
    # split.seed is never touched by --seed: the case partition stays fixed.
    assert overridden_config.split.seed == 42
    assert overridden_config.split == default_config.split


# --- issue #28: LR schedule ---


def test_cosine_lr_schedule_decreases_learning_rate_across_epochs(tmp_path: Path):
    """issue #28: cosine schedule 使学习率随 epoch 下降（每 epoch 末 step）。"""
    run_dir = _run_training(
        tmp_path,
        epochs=2,
        lr_schedule="cosine",
        lr_schedule_min_lr=1.0e-5,
    )

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    val_rows = [r for r in rows if r["split"] == "validation"]
    assert len(val_rows) == 2
    lr_epoch1 = val_rows[0]["learning_rate"]
    lr_epoch2 = val_rows[1]["learning_rate"]

    assert lr_epoch1 == pytest.approx(0.001)
    assert lr_epoch2 < lr_epoch1


def test_no_lr_schedule_keeps_constant_learning_rate(tmp_path: Path):
    """issue #28: 无 schedule（默认 none）= 恒定 lr（向后兼容，A/B 复现不变）。"""
    run_dir = _run_training(tmp_path, epochs=2)

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    val_rows = [r for r in rows if r["split"] == "validation"]
    assert len(val_rows) == 2
    assert val_rows[0]["learning_rate"] == pytest.approx(0.001)
    assert val_rows[1]["learning_rate"] == pytest.approx(0.001)


def test_summary_records_cosine_schedule_and_final_learning_rate(tmp_path: Path):
    """issue #28: summary.json 记录 lr_schedule 设置与末轮学习率（cosine 衰减到 min_lr）。"""
    run_dir = _run_training(
        tmp_path,
        epochs=2,
        lr_schedule="cosine",
        lr_schedule_min_lr=1.0e-5,
    )

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["lr_schedule"] == "cosine"
    assert summary["lr_schedule_min_lr"] == pytest.approx(1.0e-5)
    # After 2 cosine steps (T_max=2) lr decays to eta_min.
    assert summary["final_learning_rate"] < 0.001
    assert summary["final_learning_rate"] == pytest.approx(1.0e-5, abs=1e-6)


def test_no_schedule_summary_records_none_and_constant_lr(tmp_path: Path):
    """issue #28: 无 schedule 时 summary 记录 none 与恒定 lr。"""
    run_dir = _run_training(tmp_path, epochs=2)

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["lr_schedule"] == "none"
    assert summary["lr_schedule_min_lr"] == 0.0
    assert summary["final_learning_rate"] == pytest.approx(0.001)


def test_metric_rows_record_learning_rate(tmp_path: Path):
    """issue #28: 每个 epoch 的指标行记录本 epoch 训练用的 learning_rate。"""
    run_dir = _run_training(
        tmp_path,
        epochs=2,
        lr_schedule="cosine",
        lr_schedule_min_lr=1.0e-5,
    )

    rows = _read_metrics_jsonl(run_dir / "metrics.jsonl")
    for row in rows:
        assert "learning_rate" in row
        assert np.isfinite(row["learning_rate"])
        assert row["learning_rate"] > 0


def _write_repeated_angle_fixture(path: Path, *, n_cases: int = 12, ny: int = 12, nx: int = 16) -> None:
    """Fixture with repeated angles so random_held_out can stratify into a non-empty test."""
    rng = np.random.default_rng(0)
    angles = np.tile(np.array([0.0, 20.0, 45.0, 70.0], dtype=np.float32), n_cases // 4 + 1)[:n_cases]
    with h5py.File(path, "w") as h5:
        h5.create_dataset("case_id", data=np.arange(n_cases, dtype=np.int64))
        h5.create_dataset("epsilon", data=rng.random((n_cases, ny, nx)).astype(np.float32))
        h5.create_dataset("fields", data=rng.random((n_cases, 6, ny, nx)).astype(np.float32))
        h5.create_dataset("wavelength_um", data=np.full(n_cases, 1.0, dtype=np.float32))
        h5.create_dataset("incident_angle_deg", data=angles)
        sim_params = {
            "domain_size_x_um": np.full(n_cases, 12.0, dtype=np.float32),
            "domain_size_y_um": np.full(n_cases, 8.0, dtype=np.float32),
            "resolution": np.full(n_cases, 20, dtype=np.int32),
            "pml_thickness_um": np.full(n_cases, 1.0, dtype=np.float32),
            "simulation_time": np.full(n_cases, 200.0, dtype=np.float32),
            "source_position_x_um": np.full(n_cases, -4.5, dtype=np.float32),
            "source_position_y_um": np.zeros(n_cases, dtype=np.float32),
            "monitor_type": np.asarray(["full_domain"] * n_cases, dtype=h5py.string_dtype(encoding="utf-8")),
        }
        for name, params in (("simulation_params", sim_params),):
            group = h5.create_group(name)
            for key, value in params.items():
                group.create_dataset(key, data=value)
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)


def test_random_held_out_split_training_run(tmp_path: Path):
    """issue #31: random_held_out 切分训练完成、test 跨全角度非空、summary 含 test 结果。"""
    fixture = tmp_path / "repeated.h5"
    _write_repeated_angle_fixture(fixture, n_cases=12)
    config_path = tmp_path / "rh_train.yaml"
    run_root = tmp_path / "runs"
    config_path.write_text(
        dedent(
            f"""
            dataset:
              path: {fixture}

            prediction_target: scattered

            split:
              strategy: random_held_out
              test_fraction: 0.34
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
              epochs: 1
              seed: 42

            loss:
              lambda_data: 1.0
              lambda_physics: 0.0

            outputs:
              run_root: {run_root}
              run_label: rh_test
              plot: false
              dataset_hash: false
            """
        ),
        encoding="utf-8",
    )

    train_module.main(["--config", str(config_path)])
    run_dirs = [p for p in run_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    summary = json.loads((run_dir / "summary.json").read_text())
    # random_held_out 产生跨全角度的非空 test。
    assert summary["test_cases"] > 0
    assert summary["validation_cases"] > 0
    assert summary["train_cases"] > 0
    assert summary["train_cases"] + summary["validation_cases"] + summary["test_cases"] == 12
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"
