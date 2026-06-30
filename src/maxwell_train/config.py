"""Training config schema for the first-version surrogate workflow.

Defines the YAML-loaded configuration that one training run consumes: dataset
path, parameter-held-out split, declared input channels, U-Net model settings,
optimizer settings, supervised + physics loss weights, and output paths.

Training code lives behind a separate module boundary from FDTD generation
(ADR-0005); this module must not import the Meep backend. It only depends on
PyYAML and the standard library.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# First-version input channel vocabulary (Confirmed Design in the training plan).
SUPPORTED_INPUT_CHANNELS = {
    "epsilon",
    "wavelength",
    "sin_incident_angle",
    "cos_incident_angle",
    "incident_ez_real",
    "incident_ez_imag",
    "incident_hx_real",
    "incident_hx_imag",
    "incident_hy_real",
    "incident_hy_imag",
}

# First-version model vocabulary. FNO/transformer/paper architectures are a
# non-goal for the first training milestone.
SUPPORTED_MODEL_NAMES = {"unet"}

# First-version split strategy vocabulary.
SUPPORTED_SPLIT_STRATEGIES = {"parameter_held_out"}

# Physics-loss vocabulary. Missing legacy configs are resolved from
# lambda_physics: zero -> none, nonzero -> full_domain_curl.
SUPPORTED_PHYSICS_LOSSES = {"none", "full_domain_curl", "masked_curl"}


@dataclass(frozen=True)
class DatasetConfig:
    path: str


@dataclass(frozen=True)
class SplitConfig:
    strategy: str
    test_incident_angle_min_deg: float
    validation_fraction: float
    seed: int


@dataclass(frozen=True)
class InputsConfig:
    channels: tuple[str, ...]


@dataclass(frozen=True)
class ModelConfig:
    name: str
    in_channels: int
    out_channels: int
    base_channels: int
    depth: int


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    learning_rate: float
    epochs: int
    seed: int


@dataclass(frozen=True)
class MaskedPhysicsResidualConfig:
    edge_exclusion_um: float = 0.1
    source_exclusion_um: float = 0.3
    interface_exclusion_um: float = 0.1


@dataclass(frozen=True)
class MaskedPhysicsResidualMetricsConfig:
    enabled: bool = False
    edge_exclusion_um: float = 0.1
    source_exclusion_um: float = 0.3
    interface_exclusion_um: float = 0.1


@dataclass(frozen=True)
class MetricsConfig:
    masked_physics_residual: MaskedPhysicsResidualMetricsConfig = field(
        default_factory=MaskedPhysicsResidualMetricsConfig
    )


@dataclass(frozen=True)
class LossConfig:
    lambda_data: float
    lambda_physics: float = 0.0
    physics_loss: str = "none"
    masked_physics_residual: MaskedPhysicsResidualConfig = field(
        default_factory=MaskedPhysicsResidualConfig
    )


@dataclass(frozen=True)
class OutputsConfig:
    """Training run output contract (ADR-0006).

    A Training run writes to a unique, non-overwritten directory under
    ``run_root`` rather than to reusable ``checkpoint_dir`` / ``metrics_path``
    slots. ``run_label`` is an optional human-readable tag folded into the run
    directory name; ``plot`` and ``dataset_hash`` toggle optional output
    behavior and default on.
    """

    run_root: str
    run_label: str | None = None
    plot: bool = True
    dataset_hash: bool = True


# Output fields from the pre-ADR-0006 contract that are no longer accepted.
_REJECTED_OUTPUT_FIELDS = ("checkpoint_dir", "metrics_path")


@dataclass(frozen=True)
class TrainConfig:
    dataset: DatasetConfig
    split: SplitConfig
    inputs: InputsConfig
    model: ModelConfig
    training: TrainingConfig
    loss: LossConfig
    metrics: MetricsConfig
    outputs: OutputsConfig


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing required field {context!r}.{key}")
    return mapping[key]


def load_train_config(path: str | Path) -> TrainConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("training config must be a mapping")

    dataset_raw = _require(raw, "dataset", "dataset")
    dataset = DatasetConfig(path=_require(dataset_raw, "path", "dataset"))

    split_raw = _require(raw, "split", "split")
    split = SplitConfig(
        strategy=_require(split_raw, "strategy", "split"),
        test_incident_angle_min_deg=float(_require(split_raw, "test_incident_angle_min_deg", "split")),
        validation_fraction=float(_require(split_raw, "validation_fraction", "split")),
        seed=int(_require(split_raw, "seed", "split")),
    )

    inputs_raw = _require(raw, "inputs", "inputs")
    channels = tuple(_require(inputs_raw, "channels", "inputs"))

    model_raw = _require(raw, "model", "model")
    model = ModelConfig(
        name=_require(model_raw, "name", "model"),
        in_channels=int(_require(model_raw, "in_channels", "model")),
        out_channels=int(_require(model_raw, "out_channels", "model")),
        base_channels=int(_require(model_raw, "base_channels", "model")),
        depth=int(_require(model_raw, "depth", "model")),
    )

    training_raw = _require(raw, "training", "training")
    training = TrainingConfig(
        batch_size=int(_require(training_raw, "batch_size", "training")),
        learning_rate=float(_require(training_raw, "learning_rate", "training")),
        epochs=int(_require(training_raw, "epochs", "training")),
        seed=int(_require(training_raw, "seed", "training")),
    )

    loss_raw = _require(raw, "loss", "loss")
    lambda_physics = float(loss_raw.get("lambda_physics", 0.0))
    physics_loss = loss_raw.get("physics_loss")
    if physics_loss is None:
        physics_loss = "none" if lambda_physics == 0.0 else "full_domain_curl"
    if "masked_physics_residual" in loss_raw and physics_loss != "masked_curl":
        raise ValueError(
            "loss.masked_physics_residual is only supported when "
            "loss.physics_loss is masked_curl"
        )
    mask_raw = loss_raw.get("masked_physics_residual") or {}
    if not isinstance(mask_raw, dict):
        raise ValueError("loss.masked_physics_residual must be a mapping")
    loss = LossConfig(
        lambda_data=float(_require(loss_raw, "lambda_data", "loss")),
        lambda_physics=lambda_physics,
        physics_loss=str(physics_loss),
        masked_physics_residual=MaskedPhysicsResidualConfig(
            edge_exclusion_um=float(mask_raw.get("edge_exclusion_um", 0.1)),
            source_exclusion_um=float(mask_raw.get("source_exclusion_um", 0.3)),
            interface_exclusion_um=float(mask_raw.get("interface_exclusion_um", 0.1)),
        ),
    )

    metrics_raw = raw.get("metrics") or {}
    if not isinstance(metrics_raw, dict):
        raise ValueError("metrics must be a mapping")
    masked_metrics_raw = metrics_raw.get("masked_physics_residual") or {}
    if not isinstance(masked_metrics_raw, dict):
        raise ValueError("metrics.masked_physics_residual must be a mapping")
    metrics = MetricsConfig(
        masked_physics_residual=MaskedPhysicsResidualMetricsConfig(
            enabled=bool(masked_metrics_raw.get("enabled", False)),
            edge_exclusion_um=float(masked_metrics_raw.get("edge_exclusion_um", 0.1)),
            source_exclusion_um=float(masked_metrics_raw.get("source_exclusion_um", 0.3)),
            interface_exclusion_um=float(masked_metrics_raw.get("interface_exclusion_um", 0.1)),
        )
    )

    outputs_raw = _require(raw, "outputs", "outputs")
    rejected = [field for field in _REJECTED_OUTPUT_FIELDS if field in outputs_raw]
    if rejected:
        raise ValueError(
            "outputs."
            + " and outputs.".join(rejected)
            + " are no longer part of the output contract; use outputs.run_root "
            "(and optional run_label, plot, dataset_hash) for unique Training run "
            "directories (ADR-0006)"
        )
    outputs = OutputsConfig(
        run_root=_require(outputs_raw, "run_root", "outputs"),
        run_label=outputs_raw.get("run_label"),
        plot=bool(outputs_raw.get("plot", True)),
        dataset_hash=bool(outputs_raw.get("dataset_hash", True)),
    )

    config = TrainConfig(
        dataset=dataset,
        split=split,
        inputs=InputsConfig(channels=channels),
        model=model,
        training=training,
        loss=loss,
        metrics=metrics,
        outputs=outputs,
    )
    validate_train_config(config)
    return config


def validate_train_config(config: TrainConfig) -> None:
    unsupported_channels = set(config.inputs.channels) - SUPPORTED_INPUT_CHANNELS
    if unsupported_channels:
        raise ValueError(f"unsupported input channel(s): {sorted(unsupported_channels)}")

    if config.model.name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(
            f"unsupported model name {config.model.name!r}; supported: {sorted(SUPPORTED_MODEL_NAMES)}"
        )

    if config.split.strategy not in SUPPORTED_SPLIT_STRATEGIES:
        raise ValueError(
            f"unsupported split strategy {config.split.strategy!r}; "
            f"supported: {sorted(SUPPORTED_SPLIT_STRATEGIES)}"
        )

    if config.loss.lambda_data < 0:
        raise ValueError("lambda_data must be non-negative")
    if config.loss.lambda_physics < 0:
        raise ValueError("lambda_physics must be non-negative")
    if config.loss.physics_loss not in SUPPORTED_PHYSICS_LOSSES:
        raise ValueError(
            f"unsupported physics_loss {config.loss.physics_loss!r}; "
            f"supported: {sorted(SUPPORTED_PHYSICS_LOSSES)}"
        )
    if config.loss.physics_loss == "none" and config.loss.lambda_physics != 0.0:
        raise ValueError(
            "loss.physics_loss 'none' requires lambda_physics to be 0.0; "
            "use full_domain_curl or masked_curl for a nonzero physics loss"
        )
    mask = config.loss.masked_physics_residual
    for field_name, value in (
        ("edge_exclusion_um", mask.edge_exclusion_um),
        ("source_exclusion_um", mask.source_exclusion_um),
        ("interface_exclusion_um", mask.interface_exclusion_um),
    ):
        if value < 0:
            raise ValueError(f"masked_physics_residual.{field_name} must be non-negative")
    metrics_mask = config.metrics.masked_physics_residual
    for field_name, value in (
        ("edge_exclusion_um", metrics_mask.edge_exclusion_um),
        ("source_exclusion_um", metrics_mask.source_exclusion_um),
        ("interface_exclusion_um", metrics_mask.interface_exclusion_um),
    ):
        if value < 0:
            raise ValueError(
                f"metrics.masked_physics_residual.{field_name} must be non-negative"
            )

    if not (0.0 <= config.split.validation_fraction < 1.0):
        raise ValueError(
            "validation_fraction must be in [0.0, 1.0); "
            f"got {config.split.validation_fraction}"
        )

    if config.model.in_channels != len(config.inputs.channels):
        raise ValueError(
            f"model.in_channels ({config.model.in_channels}) must match the number of "
            f"declared input channels ({len(config.inputs.channels)})"
        )

    if config.model.out_channels != 6:
        raise ValueError(
            "model.out_channels must be 6 to match the HDF5 field channel contract "
            "(hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag)"
        )

    if not config.outputs.run_root or not config.outputs.run_root.strip():
        raise ValueError("outputs.run_root must be a non-empty path")
    if config.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if config.training.epochs <= 0:
        raise ValueError("training.epochs must be positive")
    if config.model.base_channels <= 0:
        raise ValueError("model.base_channels must be positive")
    if config.model.depth <= 0:
        raise ValueError("model.depth must be positive")
