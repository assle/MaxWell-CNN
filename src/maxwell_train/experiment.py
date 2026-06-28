"""Training run output management (ADR-0006).

Owns the unique, non-overwritten Training run directory created by every
training CLI invocation: directory naming, source/resolved config snapshots,
and the run manifest (status, git provenance, dataset metadata).

A Training run directory is named from the start timestamp, model name, dataset
stem, training seed, ``lambda_physics``, and an optional ``run_label``. The
directory and its partial outputs are never deleted; a run that raises is left
in place and marked ``failed`` in ``manifest.json`` so failed runs stay
inspectable.

Training code lives behind a separate module boundary from FDTD generation
(ADR-0005); this module must not import the Meep backend. It only depends on
the training-side dataset loader, PyYAML, and the standard library.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from maxwell_train.config import TrainConfig
from maxwell_train.dataset import HDF5FieldDataset

# sha256 is read in fixed-size chunks so very large HDF5 files do not need to
# be held in memory.
_SHA256_CHUNK_SIZE = 1 << 20  # 1 MiB


@dataclass(frozen=True)
class DatasetMetadata:
    """Provenance metadata for the HDF5 dataset backing a Training run."""

    path: str
    file_size_bytes: int
    sha256: str | None
    num_cases: int
    field_component_order: tuple[str, ...]


def _format_lambda_physics(value: float) -> str:
    """Render ``lambda_physics`` as a directory-name-safe token.

    ``0.0`` -> ``"0"``, ``0.1`` -> ``"0p1"``, ``1.5`` -> ``"1p5"``. The decimal
    point is replaced with ``p`` so the value stays a single path component.
    """
    if value == int(value):
        text = str(int(value))
    else:
        text = repr(float(value))
    return text.replace(".", "p").replace("-", "neg")


def _sanitize_component(value: str) -> str:
    """Collapse path-unsafe characters in a directory-name component."""
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def collect_dataset_metadata(path: str | Path, *, compute_hash: bool) -> DatasetMetadata:
    """Read size, optional sha256, case count, and field order from an HDF5 file."""
    dataset_path = Path(path)
    file_size_bytes = dataset_path.stat().st_size
    sha256: str | None = None
    if compute_hash:
        digest = hashlib.sha256()
        with dataset_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_SHA256_CHUNK_SIZE), b""):
                digest.update(chunk)
        sha256 = digest.hexdigest()

    with HDF5FieldDataset(dataset_path) as dataset:
        return DatasetMetadata(
            path=str(dataset_path),
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            num_cases=dataset.num_cases,
            field_component_order=dataset.field_component_order,
        )


def _git_info() -> dict[str, Any]:
    """Best-effort git commit and dirty state for provenance.

    Returns ``{"commit": None, "dirty": None}`` when git is unavailable or the
    cwd is not a repository, so non-repo runs still record a manifest.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}

    if commit.returncode != 0:
        return {"commit": None, "dirty": None}
    return {
        "commit": commit.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _to_serializable(obj: Any) -> Any:
    """Convert dataclass/tuple trees into JSON/YAML-safe lists and dicts."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_serializable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def _json_default(obj: Any) -> Any:
    """Fallback ``default`` for ``json.dumps`` of metric rows.

    NumPy scalars are coerced to plain Python numbers; anything else raises so
    accidental non-JSON types surface loudly instead of silently mis-serializing.
    """
    import numpy as np

    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    """Flatten a metrics row into CSV columns.

    Scalars pass through; nested mappings are expanded one level deep as
    ``parent.child`` (so a per-channel summary dict becomes columns like
    ``per_channel_relative_field_error.hx_real.median``); lists and deeper
    structures are dropped from CSV (they remain in the JSONL row).
    """
    flat: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    for leaf_key, leaf_value in sub_value.items():
                        flat[f"{key}.{sub_key}.{leaf_key}"] = leaf_value
                else:
                    flat[f"{key}.{sub_key}"] = sub_value
        elif isinstance(value, (list, tuple)):
            continue
        else:
            flat[key] = value
    return flat


class TrainingRun:
    """One unique Training run directory and its manifest/config snapshots."""

    def __init__(
        self,
        *,
        run_dir: Path,
        run_id: str,
        config: TrainConfig,
        dataset_metadata: DatasetMetadata,
        source_yaml_text: str | None,
        git_info: dict[str, Any],
        start_time: datetime,
    ) -> None:
        self._run_dir = run_dir
        self._run_id = run_id
        self._config = config
        self._dataset_metadata = dataset_metadata
        self._source_yaml_text = source_yaml_text
        self._git_info = git_info
        self._start_time = start_time

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def manifest_path(self) -> Path:
        return self._run_dir / "manifest.json"

    @property
    def config_source_path(self) -> Path:
        return self._run_dir / "config_source.yaml"

    @property
    def config_resolved_path(self) -> Path:
        return self._run_dir / "config_resolved.yaml"

    @classmethod
    def create(
        cls,
        config: TrainConfig,
        *,
        source_path: str | Path | None = None,
        now: datetime | None = None,
    ) -> "TrainingRun":
        """Create a unique Training run directory and write its initial artifacts.

        ``source_path`` is the original YAML config file, copied verbatim into
        ``config_source.yaml``. ``now`` is injectable for deterministic tests.
        """
        start_time = now or datetime.now()
        run_id = _build_run_id(config, start_time)
        run_root = Path(config.outputs.run_root)
        run_dir = _unique_run_dir(run_root, run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        source_yaml_text: str | None = None
        if source_path is not None:
            source_yaml_text = Path(source_path).read_text(encoding="utf-8")

        dataset_metadata = collect_dataset_metadata(
            config.dataset.path, compute_hash=config.outputs.dataset_hash
        )
        git_info = _git_info()

        run = cls(
            run_dir=run_dir,
            run_id=run_dir.name,
            config=config,
            dataset_metadata=dataset_metadata,
            source_yaml_text=source_yaml_text,
            git_info=git_info,
            start_time=start_time,
        )
        run._write_config_snapshots()
        run._write_manifest(status="running", end_time=None)
        return run

    def mark_completed(self, *, now: datetime | None = None) -> None:
        """Record a successful Training run without removing any outputs."""
        self._write_manifest(status="completed", end_time=now or datetime.now())

    def mark_failed(self, *, now: datetime | None = None) -> None:
        """Record a failed Training run; partial outputs are left in place."""
        self._write_manifest(status="failed", end_time=now or datetime.now())

    def read_manifest(self) -> dict[str, Any]:
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @property
    def checkpoints_dir(self) -> Path:
        """Directory holding ``best_validation.pt`` and ``final.pt``."""
        return self._run_dir / "checkpoints"

    def ensure_checkpoints_dir(self) -> Path:
        """Create the checkpoints directory if needed and return it."""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        return self.checkpoints_dir

    @property
    def best_validation_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "best_validation.pt"

    @property
    def final_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "final.pt"

    @property
    def summary_path(self) -> Path:
        return self._run_dir / "summary.json"

    def write_summary(self, summary: dict[str, Any]) -> None:
        """Write ``summary.json`` (JSON-safe) under the Training run directory."""
        self.summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=_json_default),
            encoding="utf-8",
        )

    @property
    def metrics_jsonl_path(self) -> Path:
        return self._run_dir / "metrics.jsonl"

    @property
    def metrics_csv_path(self) -> Path:
        return self._run_dir / "metrics.csv"

    def append_metric_row(self, row: dict[str, Any]) -> None:
        """Append one metrics row to ``metrics.jsonl`` and ``metrics.csv``.

        The JSONL row is the full ``row`` mapping (nested ``dict`` values like
        per-channel summaries are kept). The CSV row is a flattened projection:
        nested mappings are expanded to ``parent.child`` columns (one level deep,
        e.g. ``per_channel_relative_field_error.hx_real.median``), while lists
        are dropped. The CSV header is written on first append from the union of
        seen columns in insertion order.
        """
        jsonl_line = json.dumps(row, sort_keys=True, default=_json_default)
        with self.metrics_jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(jsonl_line + "\n")

        flat = _flatten_row(row)
        self._append_csv(flat)

    def _append_csv(self, flat_row: dict[str, Any]) -> None:
        path = self.metrics_csv_path
        existing_columns = self._csv_columns()
        # Add any new columns discovered this row, preserving insertion order.
        new_columns = [c for c in flat_row if c not in existing_columns]
        columns = existing_columns + new_columns
        if new_columns or not path.exists():
            # (Re)write the header. On the very first row this also creates the
            # file; on later rows with new columns we rewrite header + body so
            # every prior row keeps the full column set.
            self._rewrite_csv_header(columns)
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writerow(flat_row)
        self._set_csv_columns(columns)

    def _csv_columns(self) -> list[str]:
        return getattr(self, "_csv_fieldnames", [])

    def _set_csv_columns(self, columns: list[str]) -> None:
        self._csv_fieldnames = columns

    def _rewrite_csv_header(self, columns: list[str]) -> None:
        path = self.metrics_csv_path
        if not path.exists():
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
            return
        # Preserve existing data rows while extending the header to new columns.
        existing_lines = path.read_text(encoding="utf-8").splitlines()
        data_lines = existing_lines[1:] if existing_lines else []
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            reader = csv.DictReader(data_lines, fieldnames=columns)
            for row in reader:
                writer.writerow(row)

    def _write_config_snapshots(self) -> None:
        # config_source.yaml: verbatim source config when available, else the
        # resolved config so the file is always present.
        source_text = self._source_yaml_text
        if source_text is None:
            source_text = yaml.safe_dump(
                _to_serializable(self._config), sort_keys=False, allow_unicode=True
            )
        self.config_source_path.write_text(source_text, encoding="utf-8")

        resolved_text = yaml.safe_dump(
            _to_serializable(self._config), sort_keys=False, allow_unicode=True
        )
        self.config_resolved_path.write_text(resolved_text, encoding="utf-8")

    def _write_manifest(self, *, status: str, end_time: datetime | None) -> None:
        manifest: dict[str, Any] = {
            "run_id": self._run_id,
            "status": status,
            "start_time": _iso(self._start_time),
            "end_time": _iso(end_time) if end_time is not None else None,
            "git": self._git_info,
            "dataset": {
                "path": self._dataset_metadata.path,
                "file_size_bytes": self._dataset_metadata.file_size_bytes,
                "sha256": self._dataset_metadata.sha256,
                "num_cases": self._dataset_metadata.num_cases,
                "field_component_order": list(self._dataset_metadata.field_component_order),
            },
            "config": {
                "source_path": self.config_source_path.name,
                "resolved_path": self.config_resolved_path.name,
            },
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def _build_run_id(config: TrainConfig, start_time: datetime) -> str:
    """Build the descriptive base name for a Training run directory."""
    timestamp = start_time.strftime("%Y%m%d-%H%M%S")
    parts = [
        timestamp,
        _sanitize_component(config.model.name),
        _sanitize_component(Path(config.dataset.path).stem),
        f"seed{config.training.seed}",
        f"lphys{_format_lambda_physics(config.loss.lambda_physics)}",
    ]
    if config.outputs.run_label:
        parts.append(_sanitize_component(config.outputs.run_label))
    return "_".join(parts)


def _unique_run_dir(run_root: Path, run_id: str) -> Path:
    """Return a non-existing run directory, appending a counter on collisions.

    Two invocations within the same wall-clock second would otherwise produce
    the same name; the counter guarantees the second run never overwrites the
    first.
    """
    candidate = run_root / run_id
    counter = 1
    while candidate.exists():
        candidate = run_root / f"{run_id}_run{counter}"
        counter += 1
    return candidate
