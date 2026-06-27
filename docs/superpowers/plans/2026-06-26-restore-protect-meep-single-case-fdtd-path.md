# Protect The Meep Single-Case FDTD Path

> **For Claude Code / agentic workers:** Implement this plan task-by-task. Keep checkbox state current as you work. Do not use broad reset/revert commands: this workspace already contains related parameter-sweep work and documentation updates. Make targeted edits only.

**GitHub Issue:** [#1 Restore and protect the validated Meep single-case simulation path](https://github.com/assle/MaxWell-CNN/issues/1)

**Goal:** Ensure parameter-sweep batch generation sits above the already-validated single-case FDTD path and does not alter Meep backend simulation-construction semantics.

**Context:** ADR-0004 says parameter sweep expands a base single-case config through explicit, whitelisted per-case overrides, then calls the same field-extraction path used by single-case generation. Batch code owns config expansion and multi-case HDF5 organization; Meep simulation construction remains owned by the single-case FDTD path. ADR-0003 defines the HDF5 row model and `case_id` alignment for multi-case outputs.

**Architecture:** Add regression tests around the orchestration boundary, protect the current runnable Meep single-case construction semantics, and keep all batch behavior routed through `run_and_extract_fields(config)`.

**Tech Stack:** Python 3.11+, pytest, dataclasses, NumPy, h5py. PyMeep is optional in the local dev environment; non-Meep tests must pass without PyMeep installed.

---

## Confirmed Design

- `src/maxwell_fdtd/meep_backend.py` is the physical source of truth for Meep simulation construction.
- Single-case generation calls `run_and_extract_fields(config)`.
- Batch generation must call the same `run_and_extract_fields(config)` for every materialized simulation case.
- Batch generation must not construct `mp.Simulation`, set geometry, define sources, or customize Meep backend behavior directly.
- The trusted biconvex-lens material construction uses `epsilon_func=...` with `geometry=[]`, an air `default_material`, and the committed `biconvex_mask`.
- Earlier drafts described a Python-side `mp.material_function` carried by a domain-covering `mp.Block`; ADR-0004 supersedes that path because it does not run on the installed Meep 1.33.0 API.
- Non-Meep tests should verify the boundary without requiring real PyMeep.
- Real PyMeep verification remains a separate `maxwell-fdtd` environment check.

## Non-Goals

- Do not change the parameter sweep values, ordering, or case count.
- Do not add parallel generation.
- Do not add resume or overwrite behavior.
- Do not redesign the HDF5 schema.
- Do not change source, monitor, polarization, or field extraction semantics unless a separate physics validation task explicitly requires it.
- Do not edit unrelated files to clean style or comments.

## Files To Read First

- `CONTEXT.md`
- `docs/adr/0003-export-steady-state-complex-fields-to-hdf5.md`
- `docs/adr/0004-keep-parameter-sweep-above-single-case-fdtd-path.md`
- `src/maxwell_fdtd/meep_backend.py`
- `src/maxwell_fdtd/generate.py`
- `src/maxwell_fdtd/generate_batch.py`
- `tests/test_generate_batch_cli.py`
- `tests/test_meep_backend_import.py`

## Expected Starting Observation

Before fixing, check whether any code, test, or plan text still asks workers to replace `epsilon_func` and `geometry=[]` with `mp.material_function` and a domain-covering `mp.Block`. That instruction is stale. The fix is to align the plan and regression tests with ADR-0004, then ensure batch generation still routes every materialized case through `run_and_extract_fields(config)`.

---

### Task 1: Add A Non-Meep Regression Test For Meep Construction Semantics

**Files:**
- Create or modify: `tests/test_meep_backend_semantics.py`

- [ ] **Step 1: Write a failing fake-Meep test**

Add a test that injects a fake `meep` module into `sys.modules`, calls `build_simulation(load_config("configs/fdtd_lens.yaml"))`, and asserts the simulation construction contract without requiring PyMeep.

The fake module only needs enough API surface for `build_simulation`:

- `Vector3` storing `x`, `y`, `z`.
- `PML`, `Medium`, `ContinuousSource`, `Source`, and `Simulation` classes that capture constructor arguments.
- `Ez` constant.

Assert:

- `build_simulation` returns the fake `Simulation` plus a positive monitor box.
- `Simulation.kwargs["geometry"] == []`.
- `Simulation.kwargs["epsilon_func"]` is callable.
- `Simulation.kwargs["default_material"].epsilon == config.materials.epsilon_air`.
- Calling `epsilon_func(Vector3(lens_center_x_um, lens_center_y_um, 0))` returns `epsilon_lens`.
- Calling `epsilon_func` far outside the lens aperture returns `epsilon_air`.

Run:

```bash
uv run pytest tests/test_meep_backend_semantics.py -q
```

Expected before the fix: FAIL if the test still expects `material_function` and a domain-covering `Block`, or PASS if the test has already been aligned with ADR-0004.

- [ ] **Step 2: Keep the test focused**

Do not test all Meep physics here. This test is a boundary regression: it protects the construction semantics that batch work must not alter.

---

### Task 2: Protect The Trusted Single-Case Meep Backend Construction

**Files:**
- Modify: `src/maxwell_fdtd/meep_backend.py`

- [ ] **Step 1: Keep the runnable backend construction**

Keep the `epsilon_func` + `geometry=[]` path as the trusted first-version construction:

- Define a plain `epsilon_func(r)` inside `build_simulation`.
- Implement `epsilon_func` by wrapping `r.x` and `r.y` into 1x1 NumPy arrays and calling `biconvex_mask`.
- Return `epsilon_lens` inside the biconvex lens and `epsilon_air` outside.
- Pass `geometry=[]` to `mp.Simulation`.
- Pass `epsilon_func=epsilon_func` to `mp.Simulation`.
- Keep `default_material=mp.Medium(epsilon=epsilon_air)`.
- Do not introduce `mp.material_function` or a domain-covering `mp.Block` unless ADR-0004 is reopened with real PyMeep evidence.

- [ ] **Step 2: Preserve unrelated backend behavior**

Keep these existing semantics unchanged:

- `cell_size`, `boundary_layers`, `sources`, `resolution`, `k_point`, `default_material`, and `dimensions`.
- `run_and_extract_fields(config)` field order: `hx_real`, `hx_imag`, `hy_real`, `hy_imag`, `ez_real`, `ez_imag`.
- Monitor resolution and `.T` orientation currently used by extraction.

- [ ] **Step 3: Verify the new regression test**

Run:

```bash
uv run pytest tests/test_meep_backend_semantics.py -q
```

Expected: PASS.

---

### Task 3: Make The Batch Boundary Explicit In Tests

**Files:**
- Modify: `tests/test_generate_batch_cli.py`

- [ ] **Step 1: Add a focused shared-extractor regression test**

Add or strengthen a test showing that full batch generation calls `generate_batch.run_and_extract_fields(config)` once per materialized case and never calls Meep directly.

Suggested shape:

- Create a tiny batch config with two cases.
- Monkeypatch `generate_batch.run_and_extract_fields` with a fake extractor that records each received config and returns deterministic `epsilon` and `fields`.
- Run `generate_batch.main(["--batch-config", str(batch_yaml)])`.
- Assert the fake extractor was called exactly twice.
- Assert the recorded configs contain the expected per-case overrides.
- Assert the output HDF5 contains two rows.

This test should complement the existing dry-run and HDF5 writing tests. Keep it narrow; it exists to satisfy ADR-0004 and GitHub #1.

- [ ] **Step 2: Run the batch CLI tests**

Run:

```bash
uv run pytest tests/test_generate_batch_cli.py -q
```

Expected: PASS.

---

### Task 4: Check Documentation Alignment, But Avoid Churn

**Files:**
- Usually no further edits needed.

- [ ] **Step 1: Confirm docs already state the boundary**

Read:

- `docs/adr/0004-keep-parameter-sweep-above-single-case-fdtd-path.md`
- `docs/adr/0003-export-steady-state-complex-fields-to-hdf5.md`
- `CONTEXT.md`

Expected:

- ADR-0004 covers batch above single-case FDTD path and whitelisted sweep overrides.
- ADR-0003 covers HDF5 row organization and `case_id` alignment.
- `CONTEXT.md` defines `Parameter sweep`, `Simulation case`, `Columnar HDF5 parameter group`, and `Case ID`.

- [ ] **Step 2: Do not add a new ADR**

Do not create another ADR for no-overwrite, no-resume, or partial-file behavior. Those are current runtime policies protected by README/tests, not hard architectural decisions.

---

### Task 5: Run Verification

- [ ] **Step 1: Run targeted tests**

```bash
uv run pytest tests/test_meep_backend_semantics.py tests/test_generate_batch_cli.py tests/test_generate_cli.py -q
```

Expected: PASS.

- [ ] **Step 2: Run the non-Meep suite**

```bash
uv run pytest -q
```

Expected: all non-Meep tests pass; the PyMeep import test may be skipped if PyMeep is not installed.

- [ ] **Step 3: Record real PyMeep verification status**

If the `maxwell-fdtd` conda environment is available, run:

```bash
mamba run -n maxwell-fdtd pytest tests/test_meep_backend_import.py -q
```

If the environment is not available, do not fake this result. Note that real PyMeep verification remains pending.

---

## Completion Criteria

- [ ] `src/maxwell_fdtd/meep_backend.py` keeps the ADR-0004 `epsilon_func` / `geometry=[]` simulation construction path.
- [ ] A non-Meep regression test protects the trusted `epsilon_func` / empty-geometry construction semantics.
- [ ] Batch generation has an explicit regression test proving it calls the shared `run_and_extract_fields(config)` path.
- [ ] `uv run pytest -q` passes in the local dev environment.
- [ ] Any unavailable PyMeep verification is clearly reported rather than implied.
- [ ] No unrelated user or generated changes are reverted.
