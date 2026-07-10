# MaxWell-CNN

This project generates 2D FDTD datasets for a symmetric biconvex dielectric lens and exports steady-state complex fields for later surrogate-model training.

## First FDTD Scope

- Backend: PyMeep
- Dimension: 2D
- Unit: um
- Coordinates: domain-centered
- Lens: symmetric biconvex
- Materials: air and one non-dispersive lens dielectric
- Source: TMz plane wave, main direction +x, amplitude 1
- Variable source condition: incident_angle_deg
- Exported fields: Hx, Hy, Ez as real/imag channels
- Data format: HDF5

## Environments

Create the FDTD environment on macOS, Linux, or WSL2:

```bash
mamba env create -f envs/fdtd.yml
```

Create the training environment on Windows or Linux:

```bash
mamba env create --strict-channel-priority -f envs/train.yml
```

For NVIDIA GPU training, verify that the installed PyTorch build can see CUDA:

```bash
mamba run -n maxwell-train python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Generate One Case

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate --config configs/fdtd_lens.yaml --output data/lens_case.h5
```

## Generate A Parameter Sweep Batch

The batch command expands a controlled parameter sweep into multiple simulation
cases and writes them to one multi-case HDF5 file. Per-case parameters are stored
as columnar HDF5 datasets inside the file; no external manifest is produced.

```bash
# Expand and validate cases, print a summary, and exit without running Meep:
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run

# Run the full batch:
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml

# Run FDTD extraction with four worker processes while writing one HDF5 file:
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --workers 4
```

Notes for the first version:

- Batch output is a single HDF5 file (`data/lens_sweep_v1.h5`).
- `--workers` defaults to `1`. Values above `1` run multiple FDTD cases in parallel, but the main process still writes the HDF5 file.
- If the output file already exists, the command fails before invoking Meep. Delete the file manually before regenerating.
- There is no `--overwrite` and no `--resume`. If a simulation fails mid-batch, the partial HDF5 contains only the completed cases.

## Train A Surrogate

The first training CLI runs a U-Net supervised baseline by default (`lambda_physics = 0`) with an optional configurable Maxwell curl physics residual.
When PyTorch can see CUDA, training automatically runs on the GPU; otherwise it falls back to CPU.

```bash
mamba run -n maxwell-train python -m maxwell_train.train --config configs/archive/train_unet_heprior_lphys_0.yaml
```

Each invocation is one **Training run**: it trains a U-Net surrogate on a fixed-shape FDTD dataset, records per-epoch metrics, selects a best checkpoint by validation relative field error, evaluates the held-out test split only after training, and writes everything to one unique, non-overwritten run directory (ADR-0006).

The root `configs/` directory is kept as the current recommended entry surface.
Older sweep configs live under `configs/archive/`, and short smoke/debug configs
live under `configs/debug/`.

### Train / Validation / Test Roles

The split uses a **parameter-held-out** strategy (`split.strategy: parameter_held_out`): selected source/lens parameter ranges are withheld to test generalization beyond random row-level separation.

- **train** updates model weights every epoch.
- **validation** is evaluated every epoch (no gradient updates) and selects `best_validation.pt`. It drives checkpoint selection; the test split never does.
- **test** is **not** evaluated every epoch and never drives model selection. After training, test is evaluated once for `best_validation.pt` and `final.pt` and reported in `summary.json`.

### Physics Loss Config

Legacy configs that only set `lambda_physics` are resolved automatically: `0.0`
means `physics_loss: none`, and any nonzero value means
`physics_loss: full_domain_curl`. Masked clean-interior residuals use an explicit
loss family and micrometre exclusion widths:

```yaml
loss:
  lambda_data: 1.0
  lambda_physics: 3.0e-4
  physics_loss: masked_curl
  masked_physics_residual:
    edge_exclusion_um: 0.1
    source_exclusion_um: 0.3
    interface_exclusion_um: 0.1
```

If `masked_physics_residual` is enabled with `physics_loss: masked_curl`, omitted
widths default to `0.1`, `0.3`, and `0.1` um respectively. Negative widths are
rejected, and mask settings are not accepted with `full_domain_curl`.

The H/E-prior masked-loss ablation configs use the same dataset, split, input
channels, U-Net shape, epoch count, and seed as the H/E-prior baseline. They
only change the physics loss family to `masked_curl` and choose a representative
lambda from the current sweep scale:

```bash
mamba run -n maxwell-train python -m maxwell_train.train --config configs/archive/train_unet_heprior_lmasked_1e-4.yaml
mamba run -n maxwell-train python -m maxwell_train.train --config configs/archive/train_unet_heprior_lmasked_3e-4.yaml
mamba run -n maxwell-train python -m maxwell_train.train --config configs/archive/train_unet_heprior_lmasked_1e-3.yaml
```

For a short smoke/debug run before a long ablation, use one of those configs with
`training.epochs: 1`, `outputs.plot: false`, and `outputs.dataset_hash: false`.
The resulting `metrics.jsonl` rows should still include `total_loss`,
`data_loss`, `physics_loss`, `masked_pred_residual`, and
`masked_target_residual`; `summary.json` reports the final test metrics for both
`best_validation.pt` and `final.pt`.

### Output Config

The output section of each training config controls where a Training run is recorded:

```yaml
outputs:
  run_root: runs
  run_label: supervised_baseline
  plot: true
  dataset_hash: true
```

- `run_root` (required): directory under which each Training run gets its own unique subdirectory.
- `run_label` (optional): a human-readable tag folded into the run directory name.
- `plot` (default `true`): generate diagnostic plots after training.
- `dataset_hash` (default `true`): record the dataset sha256 in `manifest.json`. Set `false` for fast debug runs.

### Training Run Directory Layout

A Training run directory is named from the start timestamp, model name, dataset stem, training seed, `lambda_physics`, and optional `run_label`, e.g. `runs/20260628-153012_unet_lens_sweep_v1_seed42_lphys0_supervised_baseline/`. A second invocation never overwrites an existing run.

```text
runs/<timestamp>_<model>_<dataset>_seed<seed>_lphys<lambda>_<label>/
  config_source.yaml
  config_resolved.yaml
  manifest.json
  metrics.jsonl
  metrics.csv
  summary.json
  checkpoints/
    best_validation.pt
    final.pt
  plots/
    loss_curve.png
    loss_components_curve.png
    relative_field_error_curve.png
    physics_residual_curve.png
    per_channel_relative_error.png
```

Artifact meanings:

- `config_source.yaml` — the original config file, copied verbatim.
- `config_resolved.yaml` — the parsed/resolved config actually consumed by the run.
- `manifest.json` — run status (`running`/`completed`/`failed`), start/end timestamps, git commit + dirty state, and dataset provenance (path, file size, optional sha256, number of cases, field component order).
- `metrics.jsonl` / `metrics.csv` — one row per split per epoch (train and validation only). Each row carries loss components (`total_loss`, `data_loss`, `physics_loss`), `supervised_field_error`, `physics_residual`, and the relative field error summary.
- `summary.json` — final report with test results for both `best_validation.pt` and `final.pt`, plus `train_cases`/`validation_cases`/`test_cases`, `epochs`, `device`, and loss weights.
- `checkpoints/best_validation.pt` — selected by the lowest validation `relative_field_error_median` across epochs.
- `checkpoints/final.pt` — the model after the last epoch (always saved; no periodic `epoch_N` checkpoints).
- `plots/` — diagnostic plots derived from `metrics.jsonl` and `summary.json`, generated once after training when `plot` is `true`.

### Relative Field Error

**Relative field error** is the primary paper-facing metric. It is a full-field L2 relative error over all six exported field channels:

```
relative_field_error = ||prediction - target||_2 / (||target||_2 + eps)
```

It is computed per simulation case, then summarized per split into `mean`, `median`, `p90`, and `max`. For reporting, the **median** and **p90** are the most useful values. `best_validation.pt` is selected by the lowest validation `relative_field_error_median`. **Physics residual** (the Maxwell curl residual) is reported as an auxiliary diagnostic, even for the supervised baseline.

### Local-Only Tracking

Training run artifacts are plain files under the configured `run_root`. No external experiment-tracking service (W&B, MLflow, TensorBoard) is required or used. No per-case metric files, heatmaps, resume, or periodic checkpoints are produced.

### Verification

```bash
uv run pytest tests/test_train_config.py tests/test_train_cli.py tests/test_training_run_outputs.py -q
uv run pytest tests/test_training_plots.py tests/test_metrics.py -q
uv run pytest -q
```
