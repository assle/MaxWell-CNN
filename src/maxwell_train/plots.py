"""Training run plot generation from persisted metrics (ADR-0006).

Generates paper-friendly diagnostic plots from a finished Training run's
``metrics.jsonl`` (per-epoch train/validation rows) and ``summary.json`` (test
results for ``best_validation.pt`` / ``final.pt``). Plots are written once after
training completes; they are never updated per epoch and never recompute model
predictions. No per-case metric files are read or written.

Training code lives behind a separate module boundary from FDTD generation
(ADR-0005); this module must not import the Meep backend. It only depends on
matplotlib (non-interactive ``Agg`` backend) and the standard library.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402


# The five plots every Training run produces when ``outputs.plot`` is true.
PLOT_FILENAMES: tuple[str, ...] = (
    "loss_curve.png",
    "loss_components_curve.png",
    "relative_field_error_curve.png",
    "physics_residual_curve.png",
    "per_channel_relative_error.png",
)


def generate_run_plots(run_dir: str | Path) -> list[Path]:
    """Generate all Training run plots from persisted metrics/summary.

    ``run_dir`` is a finished Training run directory containing
    ``metrics.jsonl`` and (optionally) ``summary.json``. Plots are written to
    ``run_dir/plots/``. Returns the list of written plot paths in
    ``PLOT_FILENAMES`` order. Missing optional inputs are tolerated (a plot may
    be skipped by writing nothing is avoided; instead an empty-axis figure is
    still produced so the file set is stable).
    """
    run_dir = Path(run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_jsonl(run_dir / "metrics.jsonl")
    summary = _read_json(run_dir / "summary.json")

    train, validation = _split_rows_by_split(rows)

    written: list[Path] = []
    written.append(_plot_loss_curve(plots_dir, train, validation))
    written.append(_plot_loss_components_curve(plots_dir, train, validation))
    written.append(_plot_relative_field_error_curve(plots_dir, train, validation))
    written.append(_plot_physics_residual_curve(plots_dir, train, validation))
    written.append(_plot_per_channel_relative_error(plots_dir, summary))
    return written


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _split_rows_by_split(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [r for r in rows if r.get("split") == "train"]
    validation = [r for r in rows if r.get("split") == "validation"]
    train.sort(key=lambda r: r.get("epoch", 0))
    validation.sort(key=lambda r: r.get("epoch", 0))
    return train, validation


def _epochs(rows: Sequence[dict[str, Any]]) -> list[float]:
    return [float(r.get("epoch", i + 1)) for i, r in enumerate(rows)]


def _values(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for r in rows:
        value = r.get(key)
        out.append(float(value) if value is not None else float("nan"))
    return out


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_loss_curve(
    plots_dir: Path,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> Path:
    path = plots_dir / "loss_curve.png"
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    if train:
        ax.plot(_epochs(train), _values(train, "total_loss"), marker="o", label="train")
    if validation:
        ax.plot(
            _epochs(validation), _values(validation, "total_loss"), marker="s", label="validation"
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("total loss")
    ax.set_title("Loss curve")
    ax.legend()
    return _save_fig(fig, path)


def _plot_loss_components_curve(
    plots_dir: Path,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> Path:
    path = plots_dir / "loss_components_curve.png"
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    if train:
        ax.plot(_epochs(train), _values(train, "data_loss"), marker="o", label="train data")
        ax.plot(_epochs(train), _values(train, "physics_loss"), marker="^", label="train physics")
    if validation:
        ax.plot(_epochs(validation), _values(validation, "data_loss"), marker="s", label="val data")
        ax.plot(
            _epochs(validation), _values(validation, "physics_loss"), marker="v", label="val physics"
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss component")
    ax.set_title("Loss components")
    ax.legend()
    return _save_fig(fig, path)


def _plot_relative_field_error_curve(
    plots_dir: Path,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> Path:
    path = plots_dir / "relative_field_error_curve.png"
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    if train:
        ax.plot(
            _epochs(train),
            _values(train, "relative_field_error_median"),
            marker="o",
            label="train median",
        )
        ax.plot(
            _epochs(train),
            _values(train, "relative_field_error_p90"),
            marker="^",
            label="train p90",
        )
    if validation:
        ax.plot(
            _epochs(validation),
            _values(validation, "relative_field_error_median"),
            marker="s",
            label="validation median",
        )
        ax.plot(
            _epochs(validation),
            _values(validation, "relative_field_error_p90"),
            marker="v",
            label="validation p90",
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("relative field error")
    ax.set_title("Relative field error")
    ax.legend()
    return _save_fig(fig, path)


def _plot_physics_residual_curve(
    plots_dir: Path,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> Path:
    """Train/validation physics residual trend.

    Per-epoch rows carry a scalar ``physics_residual`` (mean over the split).
    Summary-style median/p90 physics residual fields are not written per epoch,
    so the scalar is plotted directly for both splits.
    """
    path = plots_dir / "physics_residual_curve.png"
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    if train:
        ax.plot(
            _epochs(train), _values(train, "physics_residual"), marker="o", label="train"
        )
    if validation:
        ax.plot(
            _epochs(validation),
            _values(validation, "physics_residual"),
            marker="s",
            label="validation",
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("physics residual")
    ax.set_title("Physics residual")
    ax.legend()
    return _save_fig(fig, path)


def _plot_per_channel_relative_error(
    plots_dir: Path, summary: dict[str, Any]
) -> Path:
    """Grouped bar plot of per-channel relative field error for best/final test.

    Reads ``per_channel_relative_field_error`` from the ``best_validation.test``
    and ``final.test`` sections of ``summary.json``. Each section maps a channel
    name to a ``{mean, median, p90, max}`` summary; the ``median`` is plotted.
    Does not recompute predictions.
    """
    path = plots_dir / "per_channel_relative_error.png"
    groups: dict[str, dict[str, float]] = {}
    for label in ("best_validation", "final"):
        section = summary.get(label, {})
        test_metrics = section.get("test") or {}
        per_channel = test_metrics.get("per_channel_relative_field_error")
        if isinstance(per_channel, dict):
            groups[label] = _channel_medians(per_channel)

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    if not groups:
        ax.set_title("Per-channel relative error (no summary data)")
        return _save_fig(fig, path)

    # Stable channel order from the first available group.
    channels: list[str] = []
    for group in groups.values():
        for name in group:
            if name not in channels:
                channels.append(name)

    n_groups = len(channels)
    n_series = len(groups)
    bar_width = 0.8 / max(n_series, 1)
    x = list(range(n_groups))
    for i, (label, channel_values) in enumerate(groups.items()):
        offsets = [xi + (i - (n_series - 1) / 2.0) * bar_width for xi in x]
        heights = [channel_values.get(name, float("nan")) for name in channels]
        ax.bar(offsets, heights, width=bar_width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(channels, rotation=45, ha="right")
    ax.set_ylabel("relative field error (median)")
    ax.set_title("Per-channel relative error (test)")
    ax.legend()
    return _save_fig(fig, path)


def _channel_medians(per_channel: dict[str, Any]) -> dict[str, float]:
    """Extract the median summary per channel from a per-channel metric dict."""
    out: dict[str, float] = {}
    for name, value in per_channel.items():
        if isinstance(value, dict):
            median = value.get("median")
            out[name] = float(median) if median is not None else float("nan")
        else:
            out[name] = float(value) if value is not None else float("nan")
    return out
