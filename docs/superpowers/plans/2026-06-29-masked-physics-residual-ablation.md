# Masked Physics Residual Ablation Plan

> **For Codex / agentic workers:** Implement this plan task-by-task. Keep checkbox state current as work progresses. Preserve the existing HDF5 dataset schema, current Training run output contract, and `best_validation.pt` selection rule unless a task explicitly says otherwise.

**Goal:** Add a clean-interior masked Maxwell curl residual and use it to compare supervised-only, full-domain physics-informed, and masked physics-informed training runs.

**Context:** Existing experiments show that continuing to tune the current full-domain `lambda_physics` has limited return. The full-domain residual mixes smooth interior points with source-plane neighborhoods, monitor-region edges, and material-interface bands. The next optimization direction is to test whether a clean-interior residual provides a more useful physics constraint while keeping field prediction quality as the primary checkpoint-selection criterion.

**Architecture:** Extend the training-side physics and metrics code without changing FDTD generation. Build a reusable clean-interior mask from each dataset row's monitor grid, epsilon map, source position, and resolution. Use the same Maxwell curl residual equations as the current full-domain residual, but aggregate only over mask-selected points. Report both prediction and FDTD target masked residuals, and support masked residual as an alternative physics loss family for controlled ablation.

**Tech Stack:** Python 3.11+, PyTorch, NumPy, h5py, PyYAML, pytest, matplotlib. Training-side code must remain independent of PyMeep.

---

## Confirmed Design

- Do not continue optimizing only the existing full-domain `lambda_physics` sweep.
- Add `Masked physics residual` and `Clean-interior region` using the project language in `CONTEXT.md`.
- Clean-interior masking keeps the full-domain monitor scope, then excludes:
  - monitor-region edge bands
  - source-plane neighborhoods
  - material-interface bands
- Clean-interior exclusion widths are configured in micrometres and converted to grid cells from each simulation case's `resolution`.
- First default mask widths:
  - `edge_exclusion_um: 0.1`
  - `source_exclusion_um: 0.3`
  - `interface_exclusion_um: 0.1`
- Report both:
  - `masked_pred_residual`
  - `masked_target_residual`
- Do not add `masked_pred_residual / masked_target_residual` ratio in the first milestone.
- Do not define a hard masked-residual acceptance threshold in the first milestone.
- Compare three loss families:
  - supervised-only: `L_data`
  - full-domain physics-informed: `L_data + lambda_full * L_full_domain_physics`
  - masked physics-informed: `L_data + lambda_masked * L_masked_physics`
- Do not enable full-domain and masked physics losses together by default in the first masked-residual milestone.
- Keep selecting `best_validation.pt` by lowest validation `relative_field_error_median`.
- Reports should compare:
  - `relative_field_error_median`
  - `relative_field_error_p90`
  - `full_domain_physics_residual`
  - `masked_pred_residual`
  - `masked_target_residual`

## Non-Goals

- Do not change the FDTD HDF5 schema.
- Do not change generated field values or regenerate the dataset as part of this milestone.
- Do not replace PyMeep or alter the FDTD backend.
- Do not switch to after-lens-only monitoring for the masked residual.
- Do not use masked residual as the checkpoint-selection metric in this milestone.
- Do not introduce a composite model-selection score.
- Do not introduce masked residual ratios or hard thresholds.
- Do not combine full-domain and masked physics losses in the first ablation configs.
- Do not add external experiment-tracking systems.

## Relevant Decisions

- `docs/adr/0007-evaluate-masked-residual-before-training-with-it.md`
- `docs/adr/0008-configure-clean-interior-mask-widths-in-physical-units.md`
- `docs/adr/0009-report-target-and-prediction-masked-residuals.md`
- `docs/adr/0010-compare-full-domain-and-masked-physics-losses.md`
- `docs/adr/0011-keep-relative-field-error-for-checkpoint-selection.md`
- `docs/adr/0012-keep-first-masked-residual-report-minimal.md`

## Target File Structure

- Modify: `src/maxwell_train/config.py`
- Modify: `src/maxwell_train/physics.py`
- Modify: `src/maxwell_train/losses.py`
- Modify: `src/maxwell_train/metrics.py`
- Modify: `src/maxwell_train/train.py`
- Modify: `src/maxwell_train/plots.py`
- Create or modify: `tests/test_physics_residual.py`
- Create or modify: `tests/test_train_config.py`
- Create or modify: `tests/test_metrics.py`
- Create or modify: `tests/test_train_cli.py`
- Create: `configs/train_unet_heprior_lmasked_1e-4.yaml`
- Create: `configs/train_unet_heprior_lmasked_3e-4.yaml`
- Create: `configs/train_unet_heprior_lmasked_1e-3.yaml`
- Modify: `README.md` if training commands or result interpretation need documenting.

---

### Task 1: Add Masked Residual Config

**Files:**
- Modify: `src/maxwell_train/config.py`
- Modify: `tests/test_train_config.py`

- [ ] **Step 1: Write config tests**

Assert that training configs can express:

- full-domain physics loss weight.
- masked physics loss weight.
- masked residual enablement and exclusion widths in micrometres.
- default mask widths when masked residual is enabled.
- rejection of negative exclusion widths.
- rejection of configs that enable both full-domain and masked physics losses by default unless an explicit future field allows combined losses.

Run:

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: FAIL before implementation.

- [ ] **Step 2: Implement config schema**

Add a clear config shape, for example:

```yaml
loss:
  lambda_data: 1.0
  physics_loss: masked_curl
  lambda_physics: 3.0e-4

metrics:
  masked_physics_residual:
    enabled: true
    edge_exclusion_um: 0.1
    source_exclusion_um: 0.3
    interface_exclusion_um: 0.1
```

Keep backwards compatibility for existing `lambda_physics` configs if possible, but make the resolved config explicit about whether the physics loss is `none`, `full_domain_curl`, or `masked_curl`.

- [ ] **Step 3: Run config tests**

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: PASS.

---

### Task 2: Build Clean-Interior Masks

**Files:**
- Modify: `src/maxwell_train/physics.py`
- Modify or create: `tests/test_physics_residual.py`

- [ ] **Step 1: Write mask tests**

Use small synthetic epsilon grids and dataset metadata. Assert:

- edge exclusion removes the expected border cells after converting micrometres to pixels.
- source-plane exclusion removes a vertical band around `source_position_x_um`.
- interface exclusion removes cells near epsilon transitions.
- the resulting mask keeps valid smooth interior cells.
- an empty or near-empty mask raises a clear error.

Run:

```bash
uv run pytest tests/test_physics_residual.py -q
```

Expected: FAIL before implementation.

- [ ] **Step 2: Implement mask construction**

Create a training-side helper that derives a boolean mask from:

- epsilon map
- monitor grid coordinates
- `source_position_x_um`
- `resolution`
- exclusion widths in micrometres

Use structured array/tensor operations rather than ad hoc string or shape assumptions.

- [ ] **Step 3: Run mask tests**

```bash
uv run pytest tests/test_physics_residual.py -q
```

Expected: PASS.

---

### Task 3: Add Masked Maxwell Curl Residual

**Files:**
- Modify: `src/maxwell_train/physics.py`
- Modify: `tests/test_physics_residual.py`

- [ ] **Step 1: Write masked residual tests**

Assert:

- masked residual matches full-domain residual when the mask is all true over the common finite-difference interior.
- masked residual ignores deliberately corrupted values outside the mask.
- masked residual returns per-batch values like the existing full-domain residual.
- FDTD target fields and prediction fields can be evaluated through the same function.

- [ ] **Step 2: Implement masked residual aggregation**

Reuse the current Maxwell curl residual equations. Apply the clean-interior mask on the common finite-difference interior before aggregating residual magnitudes.

- [ ] **Step 3: Run physics tests**

```bash
uv run pytest tests/test_physics_residual.py -q
```

Expected: PASS.

---

### Task 4: Wire Masked Residual Into Loss Alternatives

**Files:**
- Modify: `src/maxwell_train/losses.py`
- Modify: `src/maxwell_train/train.py`
- Modify or create: tests that cover training loss behavior.

- [ ] **Step 1: Write loss tests**

Assert:

- supervised-only loss still skips physics computation.
- `full_domain_curl` uses the existing full-domain residual.
- `masked_curl` uses the clean-interior masked residual.
- configs do not combine full-domain and masked physics losses in the first milestone.

- [ ] **Step 2: Implement loss selection**

Keep the public behavior clear:

```text
none:             L_data
full_domain_curl: L_data + lambda_physics * L_full_domain_physics
masked_curl:      L_data + lambda_physics * L_masked_physics
```

- [ ] **Step 3: Run loss and train CLI tests**

```bash
uv run pytest tests/test_train_cli.py tests/test_physics_residual.py -q
```

Expected: PASS.

---

### Task 5: Extend Metrics and Summaries

**Files:**
- Modify: `src/maxwell_train/metrics.py`
- Modify: `src/maxwell_train/train.py`
- Modify: `src/maxwell_train/plots.py`
- Modify or create: `tests/test_metrics.py`
- Modify or create: `tests/test_train_cli.py`

- [ ] **Step 1: Write metric tests**

Assert split summaries include:

- `full_domain_physics_residual`
- `masked_pred_residual`
- `masked_target_residual`

Assert summaries do not include:

- masked residual ratio
- hard threshold pass/fail status

- [ ] **Step 2: Implement metric reporting**

Compute masked prediction and target residuals during train/validation/test evaluation when masked residual metrics are enabled. Keep `best_validation.pt` selection tied to `validation.relative_field_error_median`.

- [ ] **Step 3: Update plots only if useful**

Add a simple masked residual curve only if it remains readable. Do not add plot variants that obscure the main loss and relative-field-error curves.

- [ ] **Step 4: Run metrics and training tests**

```bash
uv run pytest tests/test_metrics.py tests/test_train_cli.py tests/test_training_plots.py -q
```

Expected: PASS.

---

### Task 6: Add Ablation Configs

**Files:**
- Create: `configs/train_unet_heprior_lmasked_1e-4.yaml`
- Create: `configs/train_unet_heprior_lmasked_3e-4.yaml`
- Create: `configs/train_unet_heprior_lmasked_1e-3.yaml`
- Optionally modify: existing full-domain physics configs to resolve the physics-loss family explicitly.

- [ ] **Step 1: Add masked-loss configs**

Base the configs on the current H/E-prior training configs:

- same dataset
- same split
- same input channels
- same U-Net shape
- same epoch count and seed
- `physics_loss: masked_curl`
- lambda values matching representative existing full-domain sweeps

- [ ] **Step 2: Add a small smoke config if needed**

If full training is slow, add or document a short debug config for validating output shape and metric names before long runs.

- [ ] **Step 3: Validate config loading**

```bash
uv run pytest tests/test_train_config.py -q
```

Expected: PASS.

---

### Task 7: Run the Ablation

**Files:**
- New Training runs under `runs/`

- [ ] **Step 1: Run supervised baseline**

Use the current H/E-prior supervised baseline config, or rerun it if code changes affect metrics.

- [ ] **Step 2: Run full-domain physics-informed baseline**

Use the current best representative full-domain physics config, likely around the strongest existing nonzero candidate rather than sweeping a large grid again.

- [ ] **Step 3: Run masked physics-informed configs**

Run the masked-loss configs for a small representative lambda set first.

- [ ] **Step 4: Compare using the minimal report**

Compare only:

- `relative_field_error_median`
- `relative_field_error_p90`
- `full_domain_physics_residual`
- `masked_pred_residual`
- `masked_target_residual`

Do not use masked residual to reselect checkpoints after the fact.

---

### Task 8: Document Results

**Files:**
- Modify: `README.md` or create a focused result note under `docs/superpowers/plans/` if the project convention prefers plan-local notes.

- [ ] **Step 1: Record commands**

Document the exact training commands and configs used for the ablation.

- [ ] **Step 2: Record the compact comparison table**

Keep the table small and aligned with ADR-0012.

- [ ] **Step 3: Decide the next optimization direction**

Based on the ablation:

- If masked loss improves physics consistency without materially hurting field error, consider a narrower masked-loss lambda sweep.
- If masked loss hurts field error or fails to improve masked residual, shift to model architecture or data/split improvements instead of more physics-loss tuning.
