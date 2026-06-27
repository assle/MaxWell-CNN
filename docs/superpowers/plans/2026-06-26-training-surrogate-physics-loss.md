# Training Surrogate And Physics Loss Plan

> **For Codex / agentic workers:** Implement this plan task-by-task. Keep checkbox state current as work progresses. Preserve the existing FDTD generation path and HDF5 schema unless a task explicitly says otherwise.

**Goal:** Add the first training-side surrogate-model workflow for fixed-shape FDTD datasets, starting with a supervised U-Net-style baseline and then enabling a configurable Maxwell curl physics residual.

**Context:** The FDTD side already generates multi-case HDF5 datasets containing an epsilon map, total steady-state complex `Hx`, `Hy`, and `Ez` field channels, per-case source/lens/material parameters, and shared schema attributes. ADR-0005 keeps training code behind a separate module boundary from FDTD generation so training workflows do not import the PyMeep backend.

**Architecture:** Add a training-side package that reads HDF5 datasets, builds input channels, standardizes field channels for supervised learning, trains a fixed-shape U-Net-style surrogate, computes both field-label metrics and Maxwell curl residual metrics, and exposes a minimal training CLI driven by a YAML config.

**Tech Stack:** Python 3.11+, PyTorch, NumPy, h5py, PyYAML, pytest, tqdm, matplotlib optional for plots. The training environment must not require PyMeep.

---

## Confirmed Design

- Training code lives outside `maxwell_fdtd`, for example under `src/maxwell_train/`.
- One training run targets one fixed-shape HDF5 dataset where all cases share the same exported `Ny x Nx` grid.
- The model predicts the complete total steady-state complex field directly.
- Output channel order matches the HDF5 contract: `hx_real,hx_imag,hy_real,hy_imag,ez_real,ez_imag`.
- First-version inputs include:
  - epsilon map
  - wavelength or derived `k0` constant map
  - `sin(incident_angle)` constant map
  - `cos(incident_angle)` constant map
  - incident `Ez.real` prior map
  - incident `Ez.imag` prior map
- Do not include incident `Hx` or `Hy` priors in the first version.
- First model is a U-Net-style CNN baseline.
- First training milestone is a pure supervised baseline with `lambda_physics = 0`.
- Physics residual support is configurable and defaults off.
- Evaluation always reports physics residual metrics, even for the supervised baseline.
- Physics residual uses first-order Maxwell curl residual, not an `Ez`-only Helmholtz residual.
- Physics residual is evaluated in normalized training units aligned with the FDTD dataset and Meep-style frequency/permittivity conventions, not SI units.
- First physics residual implementation evaluates the exported full monitor region.
- Training-side channel standardization is reversible and does not rewrite the HDF5 field values.
- Splits should support parameter-held-out evaluation, including at least a high-incident-angle test split.
- The training CLI should be minimal but complete; avoid experiment-management systems in the first version.

## Non-Goals

- Do not change generated HDF5 field values or rescale data at generation time.
- Do not require PyMeep in the training environment.
- Do not implement variable-size batching, mixed-resolution training, or interpolation between output grids.
- Do not implement FNO, transformer, or paper-specific advanced architectures in the first training milestone.
- Do not implement distributed training, hyperparameter search, experiment databases, or external tracking integrations.
- Do not implement masked clean-interior residual in the first version.
- Do not switch the physics residual to SI units.
- Do not predict scattered fields or correction fields in the first version.

## Future Issue Candidates

- Add a masked clean-interior physics residual that excludes source-plane neighborhoods, monitor-region boundaries, and material-interface bands.
- Compare U-Net baseline against FNO or the paper-specific architecture after the first supervised and physics-informed baselines are stable.
- Add optional incident `Hx` and `Hy` prior channels if experiments show `Ez` prior alone is insufficient.
- Add checkpoint resume and richer experiment tracking after the minimal CLI is reliable.

## Target File Structure

- Create: `configs/train_unet_v1.yaml`
- Create: `src/maxwell_train/__init__.py`
- Create: `src/maxwell_train/config.py`
- Create: `src/maxwell_train/dataset.py`
- Create: `src/maxwell_train/input_channels.py`
- Create: `src/maxwell_train/standardization.py`
- Create: `src/maxwell_train/splits.py`
- Create: `src/maxwell_train/models/unet.py`
- Create: `src/maxwell_train/losses.py`
- Create: `src/maxwell_train/physics.py`
- Create: `src/maxwell_train/metrics.py`
- Create: `src/maxwell_train/train.py`
- Create: `tests/test_train_config.py`
- Create: `tests/test_train_dataset.py`
- Create: `tests/test_input_channels.py`
- Create: `tests/test_standardization.py`
- Create: `tests/test_splits.py`
- Create: `tests/test_unet.py`
- Create: `tests/test_physics_residual.py`
- Create: `tests/test_train_cli.py`
- Modify: `envs/train.yml`
- Modify: `pyproject.toml` only if training-side dependencies or package discovery require it.
- Modify: `README.md` with a short training command once the CLI exists.

---

### Task 1: Add Training Config Schema

**Files:**
- Create: `configs/train_unet_v1.yaml`
- Create: `src/maxwell_train/config.py`
- Create: `tests/test_train_config.py`

- [x] **Step 1: Write failing config tests**

Assert that a training config can express:

- dataset path.
- split strategy.
- input channels.
- model settings.
- batch size, learning rate, epochs, and seed.
- `lambda_data`.
- `lambda_physics`, defaulting to `0.0`.
- checkpoint and metrics output paths.

Run:

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: FAIL because `maxwell_train.config` does not exist.

- [x] **Step 2: Add the first training YAML**

Use a conservative first config:

```yaml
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
  lambda_physics: 0.0

outputs:
  checkpoint_dir: runs/unet_v1/checkpoints
  metrics_path: runs/unet_v1/metrics.json
```

- [x] **Step 3: Implement config loading and validation**

Use dataclasses or typed dictionaries consistent with existing project style. Reject unsupported input channels, unsupported model names, negative loss weights, and missing dataset paths with clear errors.

- [x] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: PASS.

---

### Task 2: Add HDF5 Training Dataset Loader

**Files:**
- Create: `src/maxwell_train/dataset.py`
- Create: `tests/test_train_dataset.py`

- [x] **Step 1: Write failing loader tests**

Use small temporary HDF5 fixtures. Assert:

- `/epsilon` has shape `[N, Ny, Nx]`.
- `/fields` has shape `[N, 6, Ny, Nx]`.
- all rows share one fixed shape.
- field channel order matches the HDF5 attribute.
- required scalar columns such as `wavelength_um` and `incident_angle_deg` are readable.
- the loader does not import `maxwell_fdtd.meep_backend`.

- [x] **Step 2: Implement `HDF5FieldDataset`**

Return one row with raw epsilon, raw fields, wavelength, incident angle, case id, and parameter metadata needed by input-channel construction and physics residuals.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_train_dataset.py -q
```

Expected: PASS.

---

### Task 3: Build Input Channels

**Files:**
- Create: `src/maxwell_train/input_channels.py`
- Create: `tests/test_input_channels.py`

- [x] **Step 1: Write failing input-channel tests**

Assert that input construction produces `[C, Ny, Nx]` with:

- epsilon map copied from HDF5.
- wavelength or `k0` broadcast to a constant map.
- `sin(angle)` and `cos(angle)` broadcast to constant maps.
- incident `Ez.real` and `Ez.imag` maps aligned to the monitor region.

- [x] **Step 2: Implement incident `Ez` prior**

Use the stored wavelength, incident angle, source convention, and monitor grid spacing to construct a background plane-wave phase map in the same exported monitor region. Keep this first implementation documented and tested against simple angle cases.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_input_channels.py -q
```

Expected: PASS.

---

### Task 4: Add Training-Side Channel Standardization

**Files:**
- Create: `src/maxwell_train/standardization.py`
- Create: `tests/test_standardization.py`

- [x] **Step 1: Write failing standardization tests**

Assert:

- statistics are dataset-level and per field channel.
- standardization is reversible.
- HDF5 raw field values are not modified.
- physics residual code can request de-standardized predictions.

- [x] **Step 2: Implement standardizer**

Store channel means and standard deviations in memory and optionally serialize them with checkpoints or metrics artifacts.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_standardization.py -q
```

Expected: PASS.

---

### Task 5: Add Parameter-Held-Out Splits

**Files:**
- Create: `src/maxwell_train/splits.py`
- Create: `tests/test_splits.py`

- [x] **Step 1: Write failing split tests**

Assert:

- high-incident-angle cases can be held out for test.
- validation rows come only from the remaining train-eligible rows.
- no case id appears in more than one split.
- split generation is deterministic for a fixed seed.

- [x] **Step 2: Implement split builder**

Start with `parameter_held_out` using `incident_angle_deg >= test_incident_angle_min_deg` as the first supported hold-out rule.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_splits.py -q
```

Expected: PASS.

---

### Task 6: Add U-Net Baseline Model

**Files:**
- Create: `src/maxwell_train/models/unet.py`
- Create: `tests/test_unet.py`

- [x] **Step 1: Write failing model tests**

Assert:

- model accepts `[B, in_channels, Ny, Nx]`.
- model returns `[B, 6, Ny, Nx]`.
- odd or non-power-of-two spatial sizes used by the current HDF5 shape are handled without silent shape drift.

- [x] **Step 2: Implement a compact U-Net**

Keep the implementation simple and configurable by `base_channels` and `depth`.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_unet.py -q
```

Expected: PASS.

---

### Task 7: Add Losses And Maxwell Curl Residual

**Files:**
- Create: `src/maxwell_train/losses.py`
- Create: `src/maxwell_train/physics.py`
- Create: `tests/test_physics_residual.py`

- [x] **Step 1: Write failing physics-residual tests**

Use analytic or synthetic fields where possible. Assert:

- field channels are reconstructed into complex `Hx`, `Hy`, and `Ez`.
- finite-difference derivatives preserve expected tensor shapes.
- residual is computed in normalized training units.
- residual accepts raw, de-standardized field values.
- `lambda_physics = 0` returns a pure supervised loss.

- [x] **Step 2: Implement supervised and physics losses**

First-version loss:

```text
L = lambda_data * L_data + lambda_physics * L_maxwell_curl
```

Use full-domain residual in the first version. Document that clean-interior masking is deferred to a future issue.

- [x] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_physics_residual.py -q
```

Expected: PASS.

---

### Task 8: Add Metrics And Minimal Training CLI

**Files:**
- Create: `src/maxwell_train/metrics.py`
- Create: `src/maxwell_train/train.py`
- Create: `tests/test_train_cli.py`
- Modify: `README.md`

- [x] **Step 1: Write failing CLI tests**

Use a tiny temporary HDF5 fixture and a very small config. Assert:

- CLI parses `--config`.
- one tiny training run completes.
- checkpoint directory is created.
- metrics JSON includes supervised field error and physics residual metrics.
- default `lambda_physics = 0` produces a supervised baseline run.

- [x] **Step 2: Implement minimal training loop**

Include:

- deterministic seed setup.
- train/validation/test split.
- dataloaders.
- model construction.
- optimizer.
- checkpoint saving.
- metrics JSON output.

- [x] **Step 3: Update README**

Add a short training command only after the CLI works.

- [x] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_train_cli.py -q
uv run pytest -q
```

Expected: PASS.

---

## Verification Checklist

- [x] Training tests pass without PyMeep installed.
- [x] The existing FDTD tests still pass.
- [x] The supervised baseline can run with `lambda_physics = 0`.
- [x] Evaluation reports physics residual metrics even when physics loss is disabled.
- [x] Enabling a small nonzero `lambda_physics` runs without changing the dataset loader or HDF5 schema.
- [x] README documents only the minimal supported training command.

