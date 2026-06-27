from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skips when PyTorch is absent

from maxwell_train import train as train_module  # noqa: E402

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


def _write_tiny_config(path: Path, *, dataset_path: str, out_dir: Path, lambda_physics: float = 0.0, epochs: int = 1) -> None:
    path.write_text(
        dedent(
            f"""
            dataset:
              path: {dataset_path}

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
              lambda_data: 1.0
              lambda_physics: {lambda_physics}

            outputs:
              checkpoint_dir: {out_dir / "checkpoints"}
              metrics_path: {out_dir / "metrics.json"}
            """
        ),
        encoding="utf-8",
    )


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


def test_tiny_training_run_completes_and_writes_outputs(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    out_dir = tmp_path / "run"
    _write_tiny_config(config_path, dataset_path=str(fixture), out_dir=out_dir, epochs=1)

    train_module.main(["--config", str(config_path)])

    # Checkpoint directory created with at least one checkpoint file.
    checkpoint_dir = out_dir / "checkpoints"
    assert checkpoint_dir.is_dir()
    assert any(checkpoint_dir.iterdir())

    # Metrics JSON exists and contains supervised + physics keys.
    metrics_path = out_dir / "metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text())
    assert "supervised_field_error" in metrics
    assert "physics_residual" in metrics
    assert metrics["device"] in {"cpu", "cuda"}
    # Supervised error is a finite number.
    assert isinstance(metrics["supervised_field_error"], (int, float))
    assert np.isfinite(metrics["supervised_field_error"])


def test_default_lambda_physics_zero_reports_physics_metrics(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    out_dir = tmp_path / "run_zero"
    # lambda_physics defaults to 0.0 in the config (omitted).
    config_path.write_text(
        dedent(
            f"""
            dataset:
              path: {fixture}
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
              epochs: 1
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              checkpoint_dir: {out_dir / "checkpoints"}
              metrics_path: {out_dir / "metrics.json"}
            """
        ),
        encoding="utf-8",
    )

    train_module.main(["--config", str(config_path)])

    metrics = json.loads((out_dir / "metrics.json").read_text())
    # Physics residual must be reported even though lambda_physics == 0.
    assert "physics_residual" in metrics
    assert np.isfinite(metrics["physics_residual"])
    assert metrics.get("lambda_physics") == 0.0


def test_nonzero_lambda_physics_runs(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train_physics.yaml"
    out_dir = tmp_path / "run_phys"
    _write_tiny_config(config_path, dataset_path=str(fixture), out_dir=out_dir, lambda_physics=0.1, epochs=1)

    train_module.main(["--config", str(config_path)])

    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert "physics_residual" in metrics
    assert "supervised_field_error" in metrics
    assert metrics.get("lambda_physics") == pytest.approx(0.1)


def test_metrics_include_per_split_breakdown(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=8, ny=12, nx=16)
    config_path = tmp_path / "tiny_train.yaml"
    out_dir = tmp_path / "run_splits"
    _write_tiny_config(config_path, dataset_path=str(fixture), out_dir=out_dir, epochs=1)

    train_module.main(["--config", str(config_path)])

    metrics = json.loads((out_dir / "metrics.json").read_text())
    # Evaluation should report metrics for test (and validation) splits.
    assert "test" in metrics or "test_supervised_field_error" in str(metrics)
    assert np.isfinite(metrics["supervised_field_error"])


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
