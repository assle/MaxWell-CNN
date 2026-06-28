from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")  # skips when matplotlib is absent

from maxwell_train.plots import PLOT_FILENAMES, generate_run_plots  # noqa: E402

FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def _channel_summary(value: float) -> dict[str, float | None]:
    return {"mean": value, "median": value, "p90": value, "max": value}


def _write_synthetic_run(run_dir: Path, *, epochs: int = 3) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for epoch in range(1, epochs + 1):
        for split in ("train", "validation"):
            rows.append(
                {
                    "epoch": epoch,
                    "split": split,
                    "total_loss": float(epoch) + (0.1 if split == "validation" else 0.0),
                    "data_loss": float(epoch),
                    "physics_loss": 0.0 if epoch % 2 else 0.05,
                    "supervised_field_error": float(epoch),
                    "physics_residual": 0.01 * epoch,
                    "relative_field_error": 0.2 * epoch,
                    "relative_field_error_mean": 0.2 * epoch,
                    "relative_field_error_median": 0.2 * epoch,
                    "relative_field_error_p90": 0.25 * epoch,
                    "relative_field_error_max": 0.3 * epoch,
                }
            )
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "epochs": epochs,
        "best_validation": {
            "epoch": 1,
            "validation_relative_field_error_median": 0.2,
            "test": {
                "supervised_field_error": 0.5,
                "physics_residual": 0.02,
                "relative_field_error_median": 0.4,
                "per_channel_relative_field_error": {
                    name: _channel_summary(0.4 + 0.01 * i)
                    for i, name in enumerate(FIELD_COMPONENT_ORDER)
                },
            },
        },
        "final": {
            "epoch": epochs,
            "test": {
                "supervised_field_error": 0.6,
                "physics_residual": 0.03,
                "relative_field_error_median": 0.45,
                "per_channel_relative_field_error": {
                    name: _channel_summary(0.45 + 0.01 * i)
                    for i, name in enumerate(FIELD_COMPONENT_ORDER)
                },
            },
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def test_generate_run_plots_creates_all_five_files(tmp_path: Path):
    run_dir = tmp_path / "run"
    _write_synthetic_run(run_dir, epochs=3)

    written = generate_run_plots(run_dir)

    assert {p.name for p in written} == set(PLOT_FILENAMES)
    plots_dir = run_dir / "plots"
    for name in PLOT_FILENAMES:
        path = plots_dir / name
        assert path.is_file(), f"missing plot {name}"
        assert path.stat().st_size > 0, f"empty plot {name}"


def test_generate_run_plots_tolerates_missing_summary(tmp_path: Path):
    # A run with metrics but no summary.json should still produce the four
    # curve plots (per-channel plot simply renders empty).
    run_dir = tmp_path / "run"
    _write_synthetic_run(run_dir, epochs=2)
    (run_dir / "summary.json").unlink()

    written = generate_run_plots(run_dir)

    assert {p.name for p in written} == set(PLOT_FILENAMES)
    for path in written:
        assert path.stat().st_size > 0


def test_plots_module_does_not_import_meep_backend():
    """ADR-0005: training-side plots must not import the Meep backend."""
    import maxwell_train.plots as plots_module

    source = Path(plots_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"plots imports meep backend: {meep_imports}"
