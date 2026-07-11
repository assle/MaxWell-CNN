from pathlib import Path
from textwrap import dedent

import pytest

from maxwell_train.config import (
    TrainConfig,
    load_train_config,
    SUPPORTED_INPUT_CHANNELS,
    SUPPORTED_MODEL_NAMES,
    SUPPORTED_PHYSICS_LOSSES,
)

TRAIN_CONFIG = Path("configs/archive/train_unet_heprior_lphys_0.yaml")


def test_loads_current_recommended_train_config():
    config = load_train_config(TRAIN_CONFIG)

    assert isinstance(config, TrainConfig)
    assert config.dataset.path == "data/lens_sweep_v1.h5"

    assert config.split.strategy == "parameter_held_out"
    assert config.split.test_incident_angle_min_deg == 60.0
    assert config.split.validation_fraction == 0.1
    assert config.split.seed == 42

    assert list(config.inputs.channels) == [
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
    ]

    assert config.model.name == "unet"
    assert config.model.in_channels == 10
    assert config.model.out_channels == 6
    assert config.model.base_channels == 32
    assert config.model.depth == 4

    assert config.training.batch_size == 8
    assert config.training.learning_rate == 0.001
    assert config.training.epochs == 20
    assert config.training.seed == 42

    assert config.loss.lambda_data == 1.0
    assert config.loss.lambda_physics == 0.0

    assert config.outputs.run_root == "runs"
    assert config.outputs.run_label == "heprior_supervised_baseline_lphys0"
    assert config.outputs.plot is True
    assert config.outputs.dataset_hash is True


def test_lambda_physics_defaults_to_zero(tmp_path: Path):
    config_yaml = tmp_path / "no_physics.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5

            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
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
              base_channels: 32
              depth: 4

            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42

            loss:
              lambda_data: 1.0

            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    config = load_train_config(config_yaml)

    assert config.loss.lambda_data == 1.0
    assert config.loss.lambda_physics == 0.0


def test_in_channels_matches_input_channels_count(tmp_path: Path):
    """The model in_channels must be consistent with the declared input channels."""
    config = load_train_config(TRAIN_CONFIG)

    assert config.model.in_channels == len(config.inputs.channels)


def test_rejects_unsupported_input_channel(tmp_path: Path):
    config_yaml = tmp_path / "bad_channel.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
                - not_a_real_channel
            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported input channel"):
        load_train_config(config_yaml)


def test_rejects_unsupported_model_name(tmp_path: Path):
    config_yaml = tmp_path / "bad_model.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: fno
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported model name"):
        load_train_config(config_yaml)


def test_rejects_negative_loss_weight(tmp_path: Path):
    config_yaml = tmp_path / "neg_loss.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: -0.5
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="lambda_physics"):
        load_train_config(config_yaml)


def test_rejects_invalid_validation_fraction(tmp_path: Path):
    config_yaml = tmp_path / "bad_frac.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 1.5
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="validation_fraction"):
        load_train_config(config_yaml)


def test_rejects_missing_dataset_path(tmp_path: Path):
    config_yaml = tmp_path / "no_dataset.yaml"
    config_yaml.write_text(
        dedent(
            """
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dataset"):
        load_train_config(config_yaml)


def test_rejects_in_channels_mismatch(tmp_path: Path):
    config_yaml = tmp_path / "mismatch.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
                - wavelength
            model:
              name: unet
              in_channels: 6
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="in_channels"):
        load_train_config(config_yaml)


def test_outputs_defaults_plot_and_dataset_hash_to_true(tmp_path: Path):
    """plot and dataset_hash default to true; run_label defaults to None."""
    config_yaml = tmp_path / "outputs_defaults.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    config = load_train_config(config_yaml)

    assert config.outputs.run_root == "runs"
    assert config.outputs.run_label is None
    assert config.outputs.plot is True
    assert config.outputs.dataset_hash is True


def test_rejects_old_checkpoint_dir_output(tmp_path: Path):
    """ADR-0006: checkpoint_dir is no longer part of the output contract."""
    config_yaml = tmp_path / "old_checkpoint.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              checkpoint_dir: runs/unet_v1/checkpoints
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checkpoint_dir"):
        load_train_config(config_yaml)


def test_rejects_old_metrics_path_output(tmp_path: Path):
    """ADR-0006: metrics_path is no longer part of the output contract."""
    config_yaml = tmp_path / "old_metrics.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
              metrics_path: runs/unet_v1/metrics.json
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metrics_path"):
        load_train_config(config_yaml)


def test_rejects_missing_run_root(tmp_path: Path):
    """outputs.run_root is required for the new output contract."""
    config_yaml = tmp_path / "no_run_root.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
            outputs:
              run_label: supervised_baseline
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="run_root"):
        load_train_config(config_yaml)


def test_supported_channel_and_model_vocabularies():
    assert SUPPORTED_INPUT_CHANNELS == {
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
    assert SUPPORTED_MODEL_NAMES == {"unet"}
    assert SUPPORTED_PHYSICS_LOSSES == {"none", "full_domain_curl", "masked_curl", "ez_wave", "masked_ez_wave"}


def test_masked_physics_loss_defaults_clean_interior_widths(tmp_path: Path):
    config_yaml = tmp_path / "masked_loss_defaults.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: 3.0e-4
              physics_loss: masked_curl
              masked_physics_residual: {}
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    config = load_train_config(config_yaml)

    assert config.loss.physics_loss == "masked_curl"
    assert config.loss.masked_physics_residual.edge_exclusion_um == 0.1
    assert config.loss.masked_physics_residual.source_exclusion_um == 0.3
    assert config.loss.masked_physics_residual.interface_exclusion_um == 0.1


def test_rejects_negative_mask_exclusion_width(tmp_path: Path):
    config_yaml = tmp_path / "negative_mask_width.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: 3.0e-4
              physics_loss: masked_curl
              masked_physics_residual:
                edge_exclusion_um: -0.1
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="edge_exclusion_um"):
        load_train_config(config_yaml)


def test_rejects_mask_settings_with_full_domain_physics_loss(tmp_path: Path):
    config_yaml = tmp_path / "full_domain_with_mask.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: 3.0e-4
              physics_loss: full_domain_curl
              masked_physics_residual:
                edge_exclusion_um: 0.1
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="masked_physics_residual.*masked_curl"):
        load_train_config(config_yaml)


def test_rejects_nonzero_physics_weight_when_physics_loss_is_none(tmp_path: Path):
    config_yaml = tmp_path / "none_with_weight.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: 3.0e-4
              physics_loss: none
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="physics_loss.*none.*lambda_physics"):
        load_train_config(config_yaml)


def test_masked_residual_metrics_config_can_enable_clean_interior_metrics(tmp_path: Path):
    config_yaml = tmp_path / "masked_metrics.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 20
              seed: 42
            loss:
              lambda_data: 1.0
              lambda_physics: 0.0
            metrics:
              masked_physics_residual:
                enabled: true
                edge_exclusion_um: 0.05
                source_exclusion_um: 0.2
                interface_exclusion_um: 0.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    config = load_train_config(config_yaml)

    masked_metrics = config.metrics.masked_physics_residual
    assert masked_metrics.enabled is True
    assert masked_metrics.edge_exclusion_um == 0.05
    assert masked_metrics.source_exclusion_um == 0.2
    assert masked_metrics.interface_exclusion_um == 0.0
    assert config.loss.physics_loss == "none"


def test_heprior_masked_loss_ablation_configs_match_baseline_contract():
    baseline = load_train_config("configs/archive/train_unet_heprior_lphys_0.yaml")

    expected = {
        "configs/archive/train_unet_heprior_lmasked_1e-4.yaml": (1.0e-4, "lphys1e-4"),
        "configs/archive/train_unet_heprior_lmasked_3e-4.yaml": (3.0e-4, "lphys3e-4"),
        "configs/archive/train_unet_heprior_lmasked_1e-3.yaml": (1.0e-3, "lphys1e-3"),
    }

    for path, (lambda_physics, label_token) in expected.items():
        config = load_train_config(path)

        assert config.dataset == baseline.dataset
        assert config.split == baseline.split
        assert config.inputs == baseline.inputs
        assert config.model == baseline.model
        assert config.training == baseline.training
        assert config.outputs.run_root == baseline.outputs.run_root
        assert config.outputs.plot == baseline.outputs.plot
        assert config.outputs.dataset_hash == baseline.outputs.dataset_hash

        assert config.loss.lambda_data == baseline.loss.lambda_data
        assert config.loss.lambda_physics == pytest.approx(lambda_physics)
        assert config.loss.physics_loss == "masked_curl"
        assert config.loss.masked_physics_residual.edge_exclusion_um == 0.1
        assert config.loss.masked_physics_residual.source_exclusion_um == 0.3
        assert config.loss.masked_physics_residual.interface_exclusion_um == 0.1
        assert config.outputs.run_label == f"heprior_masked_physics_sweep_{label_token}"


def test_heprior_maskmetrics_configs_only_enable_masked_residual_reporting():
    expected = {
        "configs/archive/train_unet_heprior_lphys_0_maskmetrics.yaml": (
            "configs/archive/train_unet_heprior_lphys_0.yaml",
            "heprior_supervised_baseline_lphys0_maskmetrics",
        ),
        "configs/archive/train_unet_heprior_lphys_1e-5_maskmetrics.yaml": (
            "configs/archive/train_unet_heprior_lphys_1e-5.yaml",
            "heprior_physics_sweep_lphys1e-5_maskmetrics",
        ),
    }

    for maskmetrics_path, (source_path, run_label) in expected.items():
        source = load_train_config(source_path)
        config = load_train_config(maskmetrics_path)

        assert config.dataset == source.dataset
        assert config.split == source.split
        assert config.inputs == source.inputs
        assert config.model == source.model
        assert config.training == source.training
        assert config.loss == source.loss
        assert config.outputs.run_root == source.outputs.run_root
        assert config.outputs.plot == source.outputs.plot
        assert config.outputs.dataset_hash == source.outputs.dataset_hash
        assert config.outputs.run_label == run_label

        masked_metrics = config.metrics.masked_physics_residual
        assert masked_metrics.enabled is True
        assert masked_metrics.edge_exclusion_um == 0.1
        assert masked_metrics.source_exclusion_um == 0.3
        assert masked_metrics.interface_exclusion_um == 0.1


def test_train_config_does_not_import_meep_backend():
    """ADR-0005: training-side code must not import the Meep backend."""
    import ast

    import maxwell_train.config as config_module

    source = Path(config_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    meep_imports = [name for name in imports if "meep" in name.lower()]
    assert not meep_imports, f"train config imports meep backend: {meep_imports}"


# --- issue #28: LR schedule config ---


def test_lr_schedule_defaults_to_none_for_backward_compatibility():
    """issue #28: 配置无 lr_schedule 字段时默认 none = 恒定 lr（向后兼容，A/B 复现不变）。"""
    config = load_train_config(TRAIN_CONFIG)

    assert config.training.lr_schedule == "none"
    assert config.training.lr_schedule_min_lr == 0.0


def test_cosine_lr_schedule_parsed_from_yaml(tmp_path: Path):
    """issue #28: lr_schedule: cosine + lr_schedule_min_lr 正确解析。"""
    config_yaml = tmp_path / "cosine.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 100
              seed: 42
              lr_schedule: cosine
              lr_schedule_min_lr: 1.0e-5
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    config = load_train_config(config_yaml)

    assert config.training.lr_schedule == "cosine"
    assert config.training.lr_schedule_min_lr == pytest.approx(1.0e-5)


def test_rejects_unsupported_lr_schedule(tmp_path: Path):
    config_yaml = tmp_path / "bad_schedule.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 100
              seed: 42
              lr_schedule: step
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported lr_schedule"):
        load_train_config(config_yaml)


def test_rejects_negative_min_lr_for_cosine(tmp_path: Path):
    config_yaml = tmp_path / "neg_min_lr.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 100
              seed: 42
              lr_schedule: cosine
              lr_schedule_min_lr: -1.0e-5
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="lr_schedule_min_lr must be non-negative"):
        load_train_config(config_yaml)


def test_rejects_min_lr_ge_learning_rate_for_cosine(tmp_path: Path):
    config_yaml = tmp_path / "min_lr_too_high.yaml"
    config_yaml.write_text(
        dedent(
            """
            dataset:
              path: data/lens_sweep_v1.h5
            split:
              strategy: parameter_held_out
              test_incident_angle_min_deg: 60.0
              validation_fraction: 0.1
              seed: 42
            inputs:
              channels:
                - epsilon
            model:
              name: unet
              in_channels: 1
              out_channels: 6
              base_channels: 32
              depth: 4
            training:
              batch_size: 8
              learning_rate: 0.001
              epochs: 100
              seed: 42
              lr_schedule: cosine
              lr_schedule_min_lr: 0.001
            loss:
              lambda_data: 1.0
            outputs:
              run_root: runs
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be less than"):
        load_train_config(config_yaml)


def test_primary_baseline_v2_100ep_coslrsched_config_contract():
    """issue #28: 100-epoch + cosine schedule config 相对 v2 baseline 只动 epoch + schedule + run_label。"""
    config = load_train_config(
        "configs/train_unet_heprior_scattered_lmasked_1e-4_v2_100ep_coslrsched.yaml"
    )
    v2 = load_train_config(
        "configs/archive/train_unet_heprior_scattered_lmasked_1e-4_v2.yaml"
    )

    # Data / split / inputs / model / loss / prediction_target unchanged.
    assert config.dataset == v2.dataset
    assert config.split == v2.split
    assert config.inputs == v2.inputs
    assert config.model == v2.model
    assert config.loss == v2.loss
    assert config.prediction_target == v2.prediction_target
    assert config.training.batch_size == v2.training.batch_size
    assert config.training.learning_rate == v2.training.learning_rate
    assert config.training.seed == v2.training.seed

    # The three deltas: epochs 40 -> 100, none -> cosine (+ min_lr), run_label.
    assert config.training.epochs == 100
    assert v2.training.epochs == 40
    assert config.training.lr_schedule == "cosine"
    assert v2.training.lr_schedule == "none"
    assert config.training.lr_schedule_min_lr == pytest.approx(1.0e-5)
    assert (
        config.outputs.run_label
        == "heprior_scattered_masked_physics_sweep_lphys1e-4_v2_100ep_coslrsched"
    )
