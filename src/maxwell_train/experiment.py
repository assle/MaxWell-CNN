"""Training run 输出管理（ADR-0006）。

掌管每次训练 CLI 调用创建的唯一、不覆盖的 Training run 目录：目录命名、source/resolved 配置快照、run manifest（状态、git 来源、数据集元数据）。

Training run 目录名由起始时间戳、模型名、数据集 stem、训练 seed、``lambda_physics``、可选 ``run_label`` 组成。目录及其部分产物从不删除；抛异常的 run 原地保留并在 ``manifest.json`` 标记为 ``failed``，使失败 run 仍可检查。

训练代码位于与 FDTD 生成分离的模块边界之后（ADR-0005）；本模块不得 import Meep 后端，仅依赖训练侧 dataset 加载器、PyYAML、标准库。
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

# sha256 按定长块读取，使超大 HDF5 文件不必整体载入内存。
_SHA256_CHUNK_SIZE = 1 << 20  # 1 MiB


@dataclass(frozen=True)
class DatasetMetadata:
    """支撑一次 Training run 的 HDF5 数据集来源元数据。"""

    path: str
    file_size_bytes: int
    sha256: str | None
    num_cases: int
    field_component_order: tuple[str, ...]


def _format_lambda_physics(value: float) -> str:
    """把 ``lambda_physics`` 渲染为目录名安全 token。

    ``0.0`` -> ``"0"``、``0.1`` -> ``"0p1"``、``1.5`` -> ``"1p5"``。小数点替换为 ``p``，使该值保持为单一路径分量。
    """
    if value == int(value):
        text = str(int(value))
    else:
        text = repr(float(value))
    return text.replace(".", "p").replace("-", "neg")


def _sanitize_component(value: str) -> str:
    """折叠目录名分量中路径不安全的字符。"""
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def collect_dataset_metadata(path: str | Path, *, compute_hash: bool) -> DatasetMetadata:
    """从 HDF5 文件读取大小、可选 sha256、case 数量与场顺序。"""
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
    """尽力获取 git commit 与 dirty 状态用于来源记录。

    当 git 不可用或 cwd 不是仓库时返回 ``{"commit": None, "dirty": None}``，使非仓库 run 仍能记录 manifest。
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
    """把 dataclass/tuple 树转换为 JSON/YAML 安全的 list 与 dict。"""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_serializable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def _json_default(obj: Any) -> Any:
    """``json.dumps`` metric 行时的兜底 ``default``。

    NumPy 标量强制转为普通 Python 数字；其余类型抛错，使意外的非 JSON 类型显式暴露而非被静默误序列化。
    """
    import numpy as np

    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    """把 metrics 行展平为 CSV 列。

    标量直通；嵌套映射展开一层为 ``parent.child``（如 per-channel 汇总 dict 变成 ``per_channel_relative_field_error.hx_real.median`` 等列）；list 与更深结构从 CSV 丢弃（仍保留在 JSONL 行中）。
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
    """一个唯一的 Training run 目录及其 manifest/config 快照。"""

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
        # 加入本行新发现的列，保持插入序。
        new_columns = [c for c in flat_row if c not in existing_columns]
        columns = existing_columns + new_columns
        if new_columns or not path.exists():
            # （重）写表头。首行时同时创建文件；后续行出现新列时重写表头 + 数据体，
            # 使每个旧行保留完整列集。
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
        # 在把表头扩展到新列的同时保留已有数据行。
        existing_lines = path.read_text(encoding="utf-8").splitlines()
        data_lines = existing_lines[1:] if existing_lines else []
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            reader = csv.DictReader(data_lines, fieldnames=columns)
            for row in reader:
                writer.writerow(row)

    def _write_config_snapshots(self) -> None:
        # config_source.yaml：有原始配置时原样写入，否则写入 resolved 配置，保证文件总存在。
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
    """构造 Training run 目录的描述性基础名。"""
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
    """返回一个不存在的 run 目录，冲突时追加计数器。

    否则同一墙钟秒内的两次调用会产生同名；计数器保证第二个 run 永不覆盖第一个。
    """
    candidate = run_root / run_id
    counter = 1
    while candidate.exists():
        candidate = run_root / f"{run_id}_run{counter}"
        counter += 1
    return candidate
