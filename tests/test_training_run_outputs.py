from __future__ import annotations

import ast
import json
from datetime import datetime
from pathlib import Path
from textwrap import dedent, indent as textwrap_indent

import h5py
import numpy as np
import pytest
import yaml

from maxwell_train.config import load_train_config
from maxwell_train.experiment import TrainingRun

FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def _write_fixture(path: Path, *, n_cases: int = 4, ny: int = 8, nx: int = 8) -> None:
    """Write a tiny HDF5 file matching the real FDTD dataset schema."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("case_id", data=np.arange(n_cases, dtype=np.int64))
        h5.create_dataset("epsilon", data=rng.random((n_cases, ny, nx)).astype(np.float32))
        h5.create_dataset("fields", data=rng.random((n_cases, 6, ny, nx)).astype(np.float32))
        h5.create_dataset("wavelength_um", data=np.full(n_cases, 1.0, dtype=np.float32))
        h5.create_dataset("incident_angle_deg", data=np.zeros(n_cases, dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)


def _write_config(
    path: Path,
    *,
    dataset_path: str,
    run_root: str,
    run_label: str | None = "supervised_baseline",
    dataset_hash: bool = True,
    lambda_physics: float = 0.0,
    seed: int = 42,
) -> None:
    outputs_lines = [f"run_root: {run_root}"]
    if run_label is not None:
        outputs_lines.append(f"run_label: {run_label}")
    outputs_lines.append(f"dataset_hash: {dataset_hash}")
    outputs_block = "\n".join(outputs_lines)
    path.write_text(
        dedent(
            f"""
            dataset:
              path: {dataset_path}

            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.25
              seed: {seed}

            inputs:
              channels:
                - epsilon

            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 4
              depth: 2

            training:
              batch_size: 2
              learning_rate: 0.001
              epochs: 1
              seed: {seed}

            loss:
              lambda_data: 1.0
              lambda_physics: {lambda_physics}

            outputs:
            """
        ).rstrip()
        + "\n"
        + textwrap_indent(outputs_block, "  ")
        + "\n",
        encoding="utf-8",
    )


def _load_config(config_path: Path) -> "object":
    return load_train_config(config_path)


def test_creates_unique_run_directory_under_run_root(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    assert run.run_dir.parent == run_root
    assert run.run_dir.is_dir()
    assert run.run_dir.name.startswith("20260628-153012_")
    # The directory name carries the descriptive run components.
    name = run.run_dir.name
    assert "_unet_" in name
    assert "_tiny_" in name  # dataset stem
    assert "_seed42_" in name
    assert "_lphys0_" in name
    assert name.endswith("_supervised_baseline")


def test_second_invocation_does_not_overwrite_first(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    # Same config + same timestamp would normally collide; the helper must keep
    # both runs distinct.
    moment = datetime(2026, 6, 28, 15, 30, 12)
    first = TrainingRun.create(config, source_path=config_path, now=moment)
    second = TrainingRun.create(config, source_path=config_path, now=moment)

    assert first.run_dir != second.run_dir
    assert first.run_dir.is_dir()
    assert second.run_dir.is_dir()
    # The first run's manifest must survive the second run's creation untouched.
    assert first.manifest_path.is_file()
    assert first.read_manifest()["run_id"] == first.run_dir.name


def test_writes_config_source_and_resolved_snapshots(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    assert run.config_source_path.is_file()
    assert run.config_resolved_path.is_file()

    # config_source.yaml is the verbatim source file (preserves the comment).
    source_text = run.config_source_path.read_text(encoding="utf-8")
    assert source_text == config_path.read_text(encoding="utf-8")

    # config_resolved.yaml is a parseable mapping carrying the new output fields.
    resolved = yaml.safe_load(run.config_resolved_path.read_text(encoding="utf-8"))
    assert resolved["outputs"]["run_root"] == str(run_root)
    assert resolved["outputs"]["run_label"] == "supervised_baseline"
    assert resolved["model"]["name"] == "unet"


def test_manifest_starts_running_then_completes(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    start = datetime(2026, 6, 28, 15, 30, 12)
    run = TrainingRun.create(config, source_path=config_path, now=start)

    manifest = run.read_manifest()
    assert manifest["status"] == "running"
    assert manifest["start_time"] == "2026-06-28T15:30:12"
    assert manifest["end_time"] is None
    assert manifest["run_id"] == run.run_dir.name

    run.mark_completed(now=datetime(2026, 6, 28, 15, 31, 0))
    manifest = run.read_manifest()
    assert manifest["status"] == "completed"
    assert manifest["end_time"] == "2026-06-28T15:31:00"


def test_failed_status_keeps_partial_outputs(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))
    # Simulate a partial output written during training before failure.
    (run.run_dir / "partial.txt").write_text("partial", encoding="utf-8")

    run.mark_failed(now=datetime(2026, 6, 28, 15, 30, 40))

    manifest = run.read_manifest()
    assert manifest["status"] == "failed"
    assert manifest["end_time"] == "2026-06-28T15:30:40"
    # Partial outputs are not deleted on failure.
    assert (run.run_dir / "partial.txt").is_file()
    assert (run.run_dir / "partial.txt").read_text(encoding="utf-8") == "partial"


def test_manifest_records_dataset_metadata_and_git(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture, n_cases=4, ny=8, nx=8)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    manifest = run.read_manifest()
    dataset = manifest["dataset"]
    assert dataset["path"] == str(fixture)
    assert dataset["file_size_bytes"] == fixture.stat().st_size
    assert dataset["num_cases"] == 4
    assert dataset["field_component_order"] == list(FIELD_COMPONENT_ORDER)
    # dataset_hash defaults to true -> sha256 is a 64-char hex digest.
    assert isinstance(dataset["sha256"], str)
    assert len(dataset["sha256"]) == 64
    int(dataset["sha256"], 16)  # valid hex

    git = manifest["git"]
    assert "commit" in git
    assert "dirty" in git


def test_dataset_hash_disabled_omits_sha256(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(
        config_path,
        dataset_path=str(fixture),
        run_root=str(run_root),
        dataset_hash=False,
    )
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    dataset = run.read_manifest()["dataset"]
    assert dataset["sha256"] is None
    assert dataset["num_cases"] == 4


def test_run_name_omits_label_when_absent(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root), run_label=None)
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    assert not run.run_dir.name.endswith("_supervised_baseline")
    assert "_lphys0" in run.run_dir.name


def test_experiment_does_not_import_meep_backend():
    """ADR-0005: training-side code must not import the Meep backend."""
    import maxwell_train.experiment as experiment_module

    source = Path(experiment_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"experiment imports meep backend: {meep_imports}"


def test_manifest_is_valid_json(tmp_path: Path):
    fixture = tmp_path / "tiny.h5"
    _write_fixture(fixture)
    config_path = tmp_path / "train.yaml"
    run_root = tmp_path / "runs"
    _write_config(config_path, dataset_path=str(fixture), run_root=str(run_root))
    config = _load_config(config_path)

    run = TrainingRun.create(config, source_path=config_path, now=datetime(2026, 6, 28, 15, 30, 12))

    # Round-trips through json without error.
    json.loads(run.manifest_path.read_text(encoding="utf-8"))
