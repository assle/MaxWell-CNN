"""第一版替代模型流程的训练配置 schema。

定义一次 training run 消耗的 YAML 配置：数据集路径、参数留出切分、声明的输入通道、U-Net 模型设置、优化器设置、监督 + 物理损失权重、输出路径。

训练代码位于与 FDTD 生成分离的模块边界之后（ADR-0005）；本模块不得 import Meep 后端，仅依赖 PyYAML 与标准库。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from maxwell_train.fields import NUM_FIELD_CHANNELS


# 第一版输入通道词汇表（训练计划中已确认的设计）。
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

# 第一版模型词汇表。FNO/transformer/paper 架构不是首个训练里程碑的目标。
SUPPORTED_MODEL_NAMES = {"unet"}

# 第一版切分策略词汇表。
SUPPORTED_SPLIT_STRATEGIES = {"parameter_held_out", "random_held_out", "geometry_held_out"}

# 物理损失词汇表。缺失的 legacy 配置按 lambda_physics 推断：
# 0 -> none，非零 -> full_domain_curl。
SUPPORTED_PHYSICS_LOSSES = {"none", "full_domain_curl", "masked_curl", "ez_wave", "masked_ez_wave"}

# 预测目标词汇表（ADR-0015）：total = 总场（监督基线，默认）；
# scattered = 散射场（总场减标定入射场先验；监督损失与标准化在散射场，评估与物理残差在重构总场）。
SUPPORTED_PREDICTION_TARGETS = {"total", "scattered", "scattered_ez"}

# LR schedule 词汇表（issue #28）：none = 恒定 lr（默认，向后兼容）；
# cosine = CosineAnnealingLR（lr -> min_lr，T_max=epochs）。
SUPPORTED_LR_SCHEDULES = {"none", "cosine"}


@dataclass(frozen=True)
class DatasetConfig:
    path: str


@dataclass(frozen=True)
class SplitConfig:
    strategy: str
    test_incident_angle_min_deg: float = 0.0
    validation_fraction: float = 0.1
    test_fraction: float = 0.0
    seed: int = 42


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
    lr_schedule: str = "none"
    lr_schedule_min_lr: float = 0.0


@dataclass(frozen=True)
class MaskedPhysicsResidualConfig:
    """clean-interior 掩膜排除宽度的共享配置（loss 与 metrics 共用同一组字段）。

    三组排除宽度（边缘、光源平面、材料界面）以微米为单位；loss 侧是否构造掩膜
    由 ``loss.physics_loss == "masked_curl"`` 决定，因此不需要 enabled 开关。
    metrics 侧通过子类 MaskedPhysicsResidualMetricsConfig 额外增加 enabled。
    """
    edge_exclusion_um: float = 0.1
    source_exclusion_um: float = 0.3
    interface_exclusion_um: float = 0.1


@dataclass(frozen=True)
class MaskedPhysicsResidualMetricsConfig(MaskedPhysicsResidualConfig):
    """metrics 侧掩膜配置：在共享排除宽度上增加 enabled 开关。

    enabled 控制是否在评估时报告 masked_pred_residual / masked_target_residual；
    loss 侧的掩膜构造不读取本字段。
    """
    enabled: bool = False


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
    """Training run 输出契约（ADR-0006）。

    一次 training run 写入 ``run_root`` 下唯一、不覆盖的目录，而非可复用的 ``checkpoint_dir`` / ``metrics_path`` 槽位。``run_label`` 是可选的人类可读标签，折入 run 目录名；``plot`` 与 ``dataset_hash`` 切换可选输出行为，默认开启。
    """

    run_root: str
    run_label: str | None = None
    plot: bool = True
    dataset_hash: bool = True


# pre-ADR-0006 契约中已不再接受的输出字段。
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
    prediction_target: str = "total"


def _require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing required field {context!r}.{key}")
    return mapping[key]



def _expected_out_channels(prediction_target: str) -> int:
    """网络输出通道数：6 通道全场（total/scattered）或 2 通道 Ez（scattered_ez）。"""
    if prediction_target == "scattered_ez":
        return 2
    return NUM_FIELD_CHANNELS


def _validate_mask_exclusions(mask: MaskedPhysicsResidualConfig, context: str) -> None:
    """校验三组排除宽度非负；loss 与 metrics 共用，避免重复校验逻辑。"""
    for field_name in ("edge_exclusion_um", "source_exclusion_um", "interface_exclusion_um"):
        if getattr(mask, field_name) < 0:
            raise ValueError(
                f"{context}.masked_physics_residual.{field_name} must be non-negative"
            )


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
        test_incident_angle_min_deg=float(split_raw.get("test_incident_angle_min_deg", 0.0)),
        validation_fraction=float(split_raw.get("validation_fraction", 0.1)),
        test_fraction=float(split_raw.get("test_fraction", 0.0)),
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
        lr_schedule=str(training_raw.get("lr_schedule", "none")),
        lr_schedule_min_lr=float(training_raw.get("lr_schedule_min_lr", 0.0)),
    )

    loss_raw = _require(raw, "loss", "loss")
    lambda_physics = float(loss_raw.get("lambda_physics", 0.0))
    physics_loss = loss_raw.get("physics_loss")
    if physics_loss is None:
        physics_loss = "none" if lambda_physics == 0.0 else "full_domain_curl"
    if "masked_physics_residual" in loss_raw and physics_loss not in ("masked_curl", "masked_ez_wave"):
        raise ValueError(
            "loss.masked_physics_residual is only supported when "
            "loss.physics_loss is masked_curl or masked_ez_wave"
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

    prediction_target = str(raw.get("prediction_target", "total"))

    config = TrainConfig(
        dataset=dataset,
        split=split,
        inputs=InputsConfig(channels=channels),
        model=model,
        training=training,
        loss=loss,
        metrics=metrics,
        outputs=outputs,
        prediction_target=prediction_target,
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

    if config.prediction_target not in SUPPORTED_PREDICTION_TARGETS:
        raise ValueError(
            f"unsupported prediction_target {config.prediction_target!r}; "
            f"supported: {sorted(SUPPORTED_PREDICTION_TARGETS)}"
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
    _validate_mask_exclusions(config.loss.masked_physics_residual, "loss")
    _validate_mask_exclusions(config.metrics.masked_physics_residual, "metrics")

    if not (0.0 <= config.split.validation_fraction < 1.0):
        raise ValueError(
            "validation_fraction must be in [0.0, 1.0); "
            f"got {config.split.validation_fraction}"
        )

    if config.split.strategy == "random_held_out":
        if not (0.0 < config.split.test_fraction < 1.0):
            raise ValueError(
                "split.test_fraction must be in (0.0, 1.0) for "
                f"random_held_out; got {config.split.test_fraction}"
            )

    if config.split.strategy == "geometry_held_out":
        if not (0.0 < config.split.test_fraction < 1.0):
            raise ValueError(
                "split.test_fraction must be in (0.0, 1.0) for "
                f"geometry_held_out; got {config.split.test_fraction}"
            )

    if config.model.in_channels != len(config.inputs.channels):
        raise ValueError(
            f"model.in_channels ({config.model.in_channels}) must match the number of "
            f"declared input channels ({len(config.inputs.channels)})"
        )

    expected_out_channels = _expected_out_channels(config.prediction_target)
    if config.model.out_channels != expected_out_channels:
        raise ValueError(
            f"model.out_channels must be {expected_out_channels} for "
            f"prediction_target {config.prediction_target!r} "
            "(6 for total/scattered full-field; 2 for scattered_ez Ez real/imag)"
        )
    if config.loss.physics_loss in ("ez_wave", "masked_ez_wave") and config.prediction_target != "scattered_ez":
        raise ValueError(
            f"physics_loss {config.loss.physics_loss!r} requires prediction_target "
            "'scattered_ez' (Ez-only + Faraday derivation)"
        )

    if not config.outputs.run_root or not config.outputs.run_root.strip():
        raise ValueError("outputs.run_root must be a non-empty path")
    if config.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if config.training.epochs <= 0:
        raise ValueError("training.epochs must be positive")
    if config.training.lr_schedule not in SUPPORTED_LR_SCHEDULES:
        raise ValueError(
            f"unsupported lr_schedule {config.training.lr_schedule!r}; "
            f"supported: {sorted(SUPPORTED_LR_SCHEDULES)}"
        )
    if config.training.lr_schedule == "cosine":
        if config.training.lr_schedule_min_lr < 0:
            raise ValueError("training.lr_schedule_min_lr must be non-negative")
        if config.training.lr_schedule_min_lr >= config.training.learning_rate:
            raise ValueError(
                "training.lr_schedule_min_lr must be less than "
                "training.learning_rate for a cosine schedule to decay"
            )
    if config.model.base_channels <= 0:
        raise ValueError("model.base_channels must be positive")
    if config.model.depth <= 0:
        raise ValueError("model.depth must be positive")
