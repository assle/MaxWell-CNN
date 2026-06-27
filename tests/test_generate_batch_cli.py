import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from maxwell_fdtd import generate_batch

BATCH_CONFIG = "configs/lens_sweep_v1.yaml"


def test_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "-m", "maxwell_fdtd.generate_batch", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--batch-config" in result.stdout
    assert "--dry-run" in result.stdout


def test_dry_run_prints_summary_and_writes_no_hdf5(tmp_path, capsys, monkeypatch):
    batch_yaml = tmp_path / "lens_sweep_v1.yaml"
    output = tmp_path / "lens_sweep_v1.h5"
    _write_lens_sweep_batch(batch_yaml, out_path=str(output))
    assert not output.exists()

    monkeypatch.setattr(generate_batch, "run_and_extract_fields", _failing_extractor)
    generate_batch.main(["--batch-config", str(batch_yaml), "--dry-run"])

    captured = capsys.readouterr()
    assert "lens_sweep_v1" in captured.out
    assert str(output) in captured.out
    assert "900" in captured.out
    assert "0" in captured.out and "70" in captured.out and "5" in captured.out  # angle range/step
    assert "0.95" in captured.out and "1.25" in captured.out and "1.55" in captured.out
    assert "2.4964" in captured.out
    assert "3.0" in captured.out and "4.2" in captured.out and "20" in captured.out  # aperture range/count
    assert not output.exists()


def test_dry_run_does_not_modify_existing_output(tmp_path, monkeypatch):
    batch_yaml = tmp_path / "tiny.yaml"
    out = tmp_path / "tiny.h5"
    out.write_text("existing output")
    _write_tiny_batch(batch_yaml, out_path=str(out))

    monkeypatch.setattr(generate_batch, "run_and_extract_fields", _failing_extractor)
    generate_batch.main(["--batch-config", str(batch_yaml), "--dry-run"])

    assert out.read_text() == "existing output"


def test_full_run_fails_when_output_exists(tmp_path, monkeypatch):
    batch_yaml = tmp_path / "tiny.yaml"
    out = tmp_path / "tiny.h5"
    out.write_text("stale")
    _write_tiny_batch(batch_yaml, out_path=str(out))

    monkeypatch.setattr(generate_batch, "run_and_extract_fields", _failing_extractor)
    with pytest.raises(SystemExit):
        generate_batch.main(["--batch-config", str(batch_yaml)])

    # Stale file is untouched and Meep was never invoked.
    assert out.read_text() == "stale"


def test_full_run_writes_hdf5_with_monkeypatched_extractor(tmp_path, monkeypatch):
    batch_yaml = tmp_path / "tiny.yaml"
    out = tmp_path / "tiny.h5"
    _write_tiny_batch(batch_yaml, out_path=str(out))

    monkeypatch.setattr(generate_batch, "run_and_extract_fields", _fake_extractor)
    generate_batch.main(["--batch-config", str(batch_yaml)])

    assert out.exists()
    with h5py.File(out, "r") as h5:
        assert h5["case_id"].shape == (2,)
        assert list(h5["case_id"][:]) == [0, 1]
        assert h5["fields"].shape == (2, 6, 8, 10)
        assert h5["epsilon"].shape == (2, 8, 10)
        assert h5["wavelength_um"].shape == (2,)
        assert h5["incident_angle_deg"].shape == (2,)
        np.testing.assert_allclose(h5["incident_angle_deg"][:], [0.0, 5.0])
        assert h5["lens_params/aperture_um"].shape == (2,)
        assert h5["material_params/epsilon_lens"].shape == (2,)


def test_full_run_calls_shared_extractor_once_per_case(tmp_path, monkeypatch):
    """ADR-0004 boundary: batch routes every case through run_and_extract_fields."""
    batch_yaml = tmp_path / "tiny.yaml"
    out = tmp_path / "tiny.h5"
    _write_tiny_batch(batch_yaml, out_path=str(out))

    recorded: list = []

    def recording_extractor(config):
        recorded.append(config)
        epsilon = np.full((8, 10), config.materials.epsilon_lens, dtype=np.float32)
        fields = np.zeros((6, 8, 10), dtype=np.float32)
        return epsilon, fields

    monkeypatch.setattr(generate_batch, "run_and_extract_fields", recording_extractor)
    generate_batch.main(["--batch-config", str(batch_yaml)])

    # The shared single-case field-extraction path is called exactly once per case.
    assert len(recorded) == 2

    # Per-case overrides are materialized into the configs passed downstream.
    assert recorded[0].source.incident_angle_deg == 0.0
    assert recorded[1].source.incident_angle_deg == 5.0
    assert recorded[0].lens.aperture_um == 4.0
    assert recorded[0].source.wavelength_um == 1.55
    assert recorded[0].materials.epsilon_lens == 2.25

    assert out.exists()
    with h5py.File(out, "r") as h5:
        assert h5["case_id"].shape == (2,)


def _failing_extractor(config):
    raise AssertionError("Meep must not run in this test")


def _fake_extractor(config):
    epsilon = np.full((8, 10), config.materials.epsilon_lens, dtype=np.float32)
    fields = np.zeros((6, 8, 10), dtype=np.float32)
    return epsilon, fields


def _write_lens_sweep_batch(path: Path, out_path: str) -> None:
    path.write_text(
        f"""
base_config: configs/fdtd_lens.yaml

dataset:
  name: lens_sweep_v1
  output: {out_path}

sweep:
  lens.aperture_um:
    uniform:
      min: 3.0
      max: 4.2
      count: 20
      seed: 42

  source.wavelength_um:
    values: [0.95, 1.25, 1.55]

  source.incident_angle_deg:
    range:
      start: 0
      stop: 70
      step: 5

  materials.epsilon_lens:
    values: [2.4964]
""",
        encoding="utf-8",
    )


def _write_tiny_batch(path: Path, out_path: str) -> None:
    path.write_text(
        f"""
base_config: configs/fdtd_lens.yaml

dataset:
  name: tiny_sweep
  output: {out_path}

sweep:
  lens.aperture_um:
    values: [4.0]

  source.wavelength_um:
    values: [1.55]

  source.incident_angle_deg:
    range:
      start: 0
      stop: 5
      step: 5

  materials.epsilon_lens:
    values: [2.25]
""",
        encoding="utf-8",
    )
