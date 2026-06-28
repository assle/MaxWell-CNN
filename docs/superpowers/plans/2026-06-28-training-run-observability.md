# Training Run Observability Plan

> **For Codex / agentic workers:** This is an implementation plan only. Do not reinterpret the split semantics: train optimizes model weights, validation selects the best checkpoint, and test is reserved for final reporting. Keep the Training run output contract aligned with ADR-0006.

**Goal:** Replace the current fixed training outputs with unique, non-overwritten Training run directories that preserve reproducible configs, traceable metadata, per-epoch train/validation metrics, final test summaries, checkpoints, and paper-friendly plots.

**Context:** The current training CLI writes a final checkpoint and one final metrics JSON after training. That is enough for a smoke run, but it does not preserve per-epoch trends, validation-based checkpoint selection, code/data provenance, or paper-facing error plots. `CONTEXT.md` now defines `Training run` and `Relative field error`; ADR-0006 records the decision to use unique Training run directories rather than reusable output slots.

**Architecture:** Keep the training code inside `src/maxwell_train/` and keep it independent from PyMeep. Add a small Training run/output layer for directory creation and manifest/config snapshots, extend metrics to compute relative field error and split-level summaries, update the training loop to evaluate train and validation every epoch, evaluate test only for `best_validation.pt` and `final.pt`, and generate plots after training from persisted metrics.

**Tech Stack:** Python 3.11+, PyTorch, NumPy, h5py, PyYAML, pytest, matplotlib. Do not add external experiment-tracking systems in this milestone.

---

## Confirmed Design

- Canonical term: `Training run`.
- Every training CLI invocation creates one unique, non-overwritten Training run directory.
- The old `outputs.checkpoint_dir` and `outputs.metrics_path` fields are not kept for compatibility.
- New output config uses `outputs.run_root`, optional `outputs.run_label`, `outputs.plot`, and `outputs.dataset_hash`.
- Training run directory name includes timestamp, model name, dataset stem, training seed, `lambda_physics`, and optional `run_label`.
- Save both `config_source.yaml` and `config_resolved.yaml`.
- Save `manifest.json` with git commit, dirty state, dataset path, file size, optional sha256, number of cases, and field component order.
- Default `outputs.dataset_hash: true`; allow disabling for temporary/debug runs.
- Save split-level metrics only by default. Do not save per-case metrics in the first version.
- `relative_field_error` is the primary paper-facing metric.
- `relative_field_error = ||pred_fields - target_fields||2 / (||target_fields||2 + eps)` over all exported field channels.
- Split-level summaries save `mean`, `median`, `p90`, and `max`.
- Paper/reporting should emphasize median and p90 relative field error.
- Every epoch records train and validation metrics.
- Test is not evaluated every epoch and must not drive model selection.
- `best_validation.pt` is selected by lowest `validation.relative_field_error_median`.
- `final.pt` is always saved.
- Test is evaluated for both `best_validation.pt` and `final.pt`; paper main results use `best_validation.pt`.
- Save train and validation total loss plus data/physics loss components.
- Plots are generated once after training, not updated every epoch.
- Failed Training runs are kept and marked `failed` in `manifest.json`.

## Non-Goals

- Do not save per-case metric files by default.
- Do not generate heatmaps or per-case prediction images in this milestone.
- Do not add confusion matrices; this is a field-regression workflow, not classification.
- Do not add periodic checkpoint saving.
- Do not add resume training.
- Do not add external tracking tools such as W&B, MLflow, or TensorBoard.
- Do not change the FDTD HDF5 schema.
- Do not import `maxwell_fdtd.meep_backend` or PyMeep from training-side code.

## Target Training Run Layout

```text
runs/
  20260628-153012_unet_lens_sweep_v1_seed42_lphys0_supervised_baseline/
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

## Target Config Shape

```yaml
outputs:
  run_root: runs
  run_label: supervised_baseline  # optional
  plot: true
  dataset_hash: true
```

## Target Files

- Modify: `configs/train_unet_v1.yaml`
- Modify: `src/maxwell_train/config.py`
- Modify: `src/maxwell_train/metrics.py`
- Modify: `src/maxwell_train/train.py`
- Create: `src/maxwell_train/experiment.py`
- Create: `src/maxwell_train/plots.py`
- Modify: `tests/test_train_config.py`
- Modify: `tests/test_train_cli.py`
- Create: `tests/test_training_run_outputs.py` if the existing CLI tests become too broad.
- Modify: `README.md`

---

### Task 1: Update Training Config Outputs

**Files:**
- Modify: `configs/train_unet_v1.yaml`
- Modify: `src/maxwell_train/config.py`
- Modify: `tests/test_train_config.py`

- [x] **Step 1: Update config tests**

Assert that outputs require `run_root` and support optional:

- `run_label`
- `plot`, defaulting to `true`
- `dataset_hash`, defaulting to `true`

Assert that old `checkpoint_dir` and `metrics_path` are no longer accepted as the output contract.

Run:

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: FAIL before config implementation.

- [x] **Step 2: Update config schema**

Replace output path fields with the new Training run output fields. Keep validation errors explicit.

- [x] **Step 3: Update `configs/train_unet_v1.yaml`**

Use:

```yaml
outputs:
  run_root: runs
  run_label: supervised_baseline
  plot: true
  dataset_hash: true
```

- [x] **Step 4: Run config tests**

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: PASS.

---

### Task 2: Add Training Run Output Management

**Files:**
- Create: `src/maxwell_train/experiment.py`
- Create or modify: `tests/test_training_run_outputs.py`

- [x] **Step 1: Write output-management tests**

Use a temporary directory and a minimal loaded config. Assert:

- a unique Training run directory is created under `run_root`.
- a second invocation with the same config does not overwrite the first directory.
- directory name contains timestamp, model name, dataset stem, seed, `lambda_physics`, and optional `run_label`.
- `config_source.yaml` and `config_resolved.yaml` are written.
- `manifest.json` starts as `running`.
- failed status can be written without deleting partial outputs.

Run:

```bash
uv run pytest tests/test_training_run_outputs.py -q
```

Expected: FAIL before implementation.

- [x] **Step 2: Implement Training run directory creation**

Create an `ExperimentRun` or `TrainingRun` helper that owns:

- run paths
- config snapshots
- manifest write/update
- metric row appenders
- summary writing

Use `TrainingRun` in names if possible, to match the canonical term.

> Slice note (2026-06-28): `TrainingRun` in `src/maxwell_train/experiment.py` owns run paths, config snapshots, and manifest write/update (status running/completed/failed). The metric-row appenders and summary writing are deferred to later tasks (Task 3 metrics + Task 4 training-loop wiring), which are out of scope for this slice.

- [x] **Step 3: Add manifest metadata**

Record:

- run id
- status: `running`, `completed`, or `failed`
- start/end timestamps
- git commit
- git dirty state
- dataset path
- dataset file size
- dataset sha256 when `dataset_hash` is true
- number of cases
- field component order

- [x] **Step 4: Run output-management tests**

```bash
uv run pytest tests/test_training_run_outputs.py -q
```

Expected: PASS.

---

### Task 3: Extend Metrics For Paper-Friendly Summaries

**Files:**
- Modify: `src/maxwell_train/metrics.py`
- Modify or create tests for metrics behavior.

- [x] **Step 1: Write metric tests**

Assert:

- `relative_field_error` computes full-field L2 relative error over all six field channels.
- per-channel relative field error computes the same ratio channel-by-channel.
- split summaries include `mean`, `median`, `p90`, and `max`.
- NaN/Inf values are JSON-cleaned or rejected clearly.

Run:

```bash
uv run pytest tests/test_train_cli.py tests/test_physics_residual.py -q
```

Expected: FAIL before metric implementation if new assertions are added.

> Slice note (2026-06-28, issue #7): metric tests live in `tests/test_metrics.py`. The `tests/test_train_cli.py` portion still fails here — but from the pre-existing #6 output-contract rejection (tiny config uses the removed `checkpoint_dir`/`metrics_path`), not from metrics. Wiring `train.py`/`test_train_cli.py` to the new metrics is Task 4.

- [x] **Step 2: Implement relative field error metrics**

Compute on raw FDTD-scale predictions and targets after de-standardization.

- [x] **Step 3: Implement split-level summary helpers**

Do not store per-case rows by default. Use per-case values in memory to compute split summaries, then discard.

- [x] **Step 4: Run metric tests**

```bash
uv run pytest tests/test_train_cli.py tests/test_physics_residual.py -q
```

Expected: PASS.

> Slice note (2026-06-28, issue #7): `tests/test_physics_residual.py` and `tests/test_metrics.py` PASS. `tests/test_train_cli.py` still has the 4 pre-existing failures from the #6 output-contract change (Task 4 territory); the metrics themselves are verified by `tests/test_metrics.py`.

---

### Task 4: Update Training Loop Evaluation Semantics

**Files:**
- Modify: `src/maxwell_train/train.py`
- Modify: `tests/test_train_cli.py`

- [x] **Step 1: Write training-loop tests**

Use a tiny HDF5 fixture and a short config. Assert:

- `metrics.jsonl` includes train and validation rows for each epoch.
- `metrics.jsonl` does not include per-epoch test rows.
- train and validation rows include total, data, and physics loss summaries.
- `best_validation.pt` exists.
- `final.pt` exists.
- `summary.json` includes test results for both `best_validation` and `final`.
- best checkpoint is selected by lowest validation median relative field error.

Run:

```bash
uv run pytest tests/test_train_cli.py -q
```

Expected: FAIL before training-loop changes.

> Slice note (2026-06-28, issue #8): tests cover the per-epoch train/validation rows, no per-epoch test rows, loss components, relative field error summaries, the Training run directory + `metrics.jsonl`/`metrics.csv`, and failed-run manifest marking.
>
> Slice note (2026-06-28, issue #9): the remaining `best_validation.pt` / `final.pt` / `summary.json` / best-checkpoint-selection assertions are now written and pass (`test_saves_best_validation_and_final_checkpoints`, `test_summary_json_exists_and_has_test_results`, `test_metrics_jsonl_still_has_no_per_epoch_test_rows_after_test_eval`, `test_best_checkpoint_matches_lowest_validation_median`).

- [x] **Step 2: Refactor loss computation**

Return loss components separately:

- total loss
- data loss
- physics loss

Use the same formula for train and validation loss. Validation loss must not backpropagate.

- [x] **Step 3: Evaluate train and validation every epoch**

For each epoch:

- train one epoch on train set.
- evaluate train split without gradient updates.
- evaluate validation split without gradient updates.
- append split-level metrics to `metrics.jsonl` and `metrics.csv`.
- update `best_validation.pt` when validation median relative field error improves.

> Slice note (2026-06-28, issue #8 → #9): per-epoch train/validation evaluation + `metrics.jsonl`/`metrics.csv` rows landed in #8. The `best_validation.pt` selection clause (lowest validation `relative_field_error_median`, never test) landed in #9.

- [x] **Step 4: Evaluate test only after training**

After training:

- save `final.pt`.
- load or use `best_validation.pt` and evaluate test.
- evaluate test for `final.pt`.
- write both results to `summary.json`.

> Slice note (2026-06-28, issue #9): implemented. `final.pt` always saved; `best_validation.pt` saved on validation-median improvement; both checkpoints reloaded from disk and evaluated on the test split after training; results written to `summary.json`. Test is never evaluated per epoch and never drives selection.

- [x] **Step 5: Handle failed runs**

Wrap the top-level training execution so unexpected exceptions mark the Training run as `failed` in `manifest.json` before re-raising.

- [x] **Step 6: Run training CLI tests**

```bash
uv run pytest tests/test_train_cli.py -q
```

Expected: PASS.

---

### Task 5: Add Plot Generation From Persisted Metrics

**Files:**
- Create: `src/maxwell_train/plots.py`
- Modify: `src/maxwell_train/train.py`
- Add or modify plot tests.

- [x] **Step 1: Write plot tests**

Use a small synthetic `metrics.jsonl` and `summary.json`. Assert that plot generation writes:

- `loss_curve.png`
- `loss_components_curve.png`
- `relative_field_error_curve.png`
- `physics_residual_curve.png`
- `per_channel_relative_error.png`

Do not test visual beauty; assert files exist and are non-empty.

Run:

```bash
uv run pytest tests/test_plot.py tests/test_train_cli.py -q
```

Expected: FAIL before plot implementation if new tests are added.

> Slice note (2026-06-28, issue #10): plot tests live in `tests/test_training_plots.py` (synthetic metrics/summary, dedicated to the training-run plots) plus two CLI tests in `tests/test_train_cli.py` (`test_plot_true_generates_all_plots`, `test_plot_false_skips_plots_but_keeps_metrics_and_summary`). `tests/test_plot.py` is the unrelated FDTD HDF5 preview test and is left untouched.

- [x] **Step 2: Implement plots**

Generate plots once after training completes:

- `loss_curve.png`: train and validation total loss.
- `loss_components_curve.png`: train/validation data loss and physics loss.
- `relative_field_error_curve.png`: train/validation median and p90 relative field error.
- `physics_residual_curve.png`: train/validation median and p90 physics residual.
- `per_channel_relative_error.png`: validation and test per-channel relative error for `best_validation.pt`.

> Slice note (2026-06-28, issue #10): implemented in `src/maxwell_train/plots.py`. Per-epoch rows carry a scalar `physics_residual`, so `physics_residual_curve.png` plots that scalar for train/validation (no invented per-case physics files). `per_channel_relative_error.png` is a grouped bar of the `median` per-channel relative field error from `summary.json`'s `best_validation.test` / `final.test` sections — predictions are not recomputed.

- [x] **Step 3: Respect `outputs.plot`**

If `plot: false`, skip plot generation but still write metrics and summary.

- [x] **Step 4: Run plot tests**

```bash
uv run pytest tests/test_plot.py tests/test_train_cli.py -q
```

Expected: PASS.

---

### Task 6: Update Documentation

**Files:**
- Modify: `README.md`
- Optionally modify: `docs/superpowers/plans/2026-06-26-training-surrogate-physics-loss.md` only if cross-linking is useful.

- [x] **Step 1: Update README training command/output docs**

Document:

- the new `outputs.run_root` config.
- the Training run directory structure.
- that validation selects `best_validation.pt`.
- that test is reserved for final reporting.
- that relative field error is the primary paper-facing metric.

- [x] **Step 2: Mention no external tracking dependency**

Make clear that Training run artifacts are local files under `runs/`.

> Slice note (2026-06-28, issue #11): README's "Train A Surrogate" section now documents the output config, full run directory layout, artifact meanings, train/validation/test roles, relative field error, local-only tracking, and verification commands. No cross-link added to the 2026-06-26 physics-loss plan (optional, not needed).

---

### Task 7: Verification

- [x] **Step 1: Run focused tests**

```bash
uv run pytest tests/test_train_config.py tests/test_train_cli.py tests/test_training_run_outputs.py -q
```

- [x] **Step 2: Run plot/metrics tests**

```bash
uv run pytest tests/test_plot.py tests/test_physics_residual.py -q
```

> Slice note (2026-06-28, issue #11): the issue's requested plot/metrics command is `uv run pytest tests/test_training_plots.py tests/test_metrics.py -q`, which was run and passes. The plan's literal `tests/test_plot.py tests/test_physics_residual.py` pair (FDTD preview + physics residual) also passes.

- [x] **Step 3: Run full non-Meep suite**

```bash
uv run pytest -q
```

Expected: PASS without PyMeep installed.

> Slice note (2026-06-28, issue #11): full suite passes (187 passed, 1 skipped — PyMeep not installed).

---

## Open Risks

- Evaluating train and validation every epoch adds extra inference cost. This is intentional for comparable diagnostics, but may become expensive on large datasets.
- Dataset sha256 improves traceability but can slow startup for very large HDF5 files; `outputs.dataset_hash: false` exists for debug runs.
- Full-domain physics residual can be influenced by boundaries, source regions, and material interfaces. Treat it as an auxiliary diagnostic until a masked clean-interior residual is designed.
- Without per-case metric files, CDFs, boxplots, and worst-case case analysis are not available from the default Training run artifacts. Add a separate analysis workflow later if needed.
