# Parameter Sweep Batch Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or an equivalent step-by-step TDD workflow. Implement this plan task-by-task and keep checkbox state current.

**Goal:** Add first-version parameter-sweep batch generation for FDTD datasets, producing one multi-case HDF5 file from a controlled sweep over wavelength, incident angle, lens relative permittivity, and aperture.

**Context:** `CONTEXT.md` defines a `Parameter sweep` as controlled per-case parameter values expanded into multiple simulation cases for one FDTD dataset. ADR-0003 requires per-case scalar metadata to live in columnar HDF5 parameter groups, not JSON blobs or a separate manifest.

**Architecture:** Keep the existing single-case path trusted and reusable. Add a batch layer that loads a base single-case config, expands a deterministic parameter sweep into validated `Simulation case` configs, and runs those configs sequentially through the existing Meep backend. The batch writer appends each successful case to one HDF5 file and stores complete per-case parameter columns inside the HDF5 file.

**Tech Stack:** Python 3.11+, dataclasses, PyYAML, NumPy, h5py, pytest, tqdm, PyMeep in the `maxwell-fdtd` conda environment.

---

## Confirmed Design

- Parameter sweep name: `lens_sweep_v1`.
- Base config: `configs/fdtd_lens.yaml`.
- Output: `data/lens_sweep_v1.h5`.
- No external `manifest.csv`.
- Store complete per-case parameter columns in HDF5.
- Add top-level `/case_id` dataset.
- `incident_angle_deg`: `0` to `70` degrees inclusive, step `5`.
- Incident angle definition: signed angle relative to main `+x` propagation direction, not relative to the y-axis.
- `wavelength_um`: `[0.95, 1.25, 1.55]`.
- `epsilon_lens`: `[2.4964]`, equal to `1.58 ** 2`.
- `aperture_um`: global uniform random sample, range `[3.0, 4.2]`, `count = 20`, fixed seed.
- Combination rule: sample aperture once globally, then Cartesian product with wavelength, incident angle, and epsilon.
- Case count: `20 * 3 * 15 * 1 = 900`.
- Case order: aperture outer loop, wavelength middle loop, incident angle inner loop.
- Runtime mode: single process, sequential.
- Strict validation: validate every expanded case before running Meep; any invalid case stops the batch.
- Output existence: if the target HDF5 already exists, fail immediately.
- No `--overwrite`.
- No `--resume`.
- Support `--dry-run`: expand and validate cases, print summary, do not call Meep and do not write the output HDF5.

## Non-Goals

- Do not add model training code.
- Do not add parallel generation.
- Do not add resume or overwrite behavior.
- Do not add skip-invalid behavior.
- Do not change the physical meaning of existing single-case configs.
- Do not create a new ADR unless the HDF5 storage decision changes beyond ADR-0003.

## Target File Structure

- Create: `configs/lens_sweep_v1.yaml`
- Create: `src/maxwell_fdtd/batch_config.py`
- Create: `src/maxwell_fdtd/generate_batch.py`
- Modify: `src/maxwell_fdtd/hdf5.py`
- Modify: `src/maxwell_fdtd/generate.py` only if shared metadata helpers are extracted.
- Modify: `README.md`
- Create: `tests/test_batch_config.py`
- Create: `tests/test_generate_batch_cli.py`
- Modify: `tests/test_hdf5_schema.py`

---

### Task 1: Add Batch Config Format And Loader

**Files:**
- Create: `configs/lens_sweep_v1.yaml`
- Create: `src/maxwell_fdtd/batch_config.py`
- Create: `tests/test_batch_config.py`

- [ ] **Step 1: Write failing tests for the confirmed sweep**

Create tests that load `configs/lens_sweep_v1.yaml` and assert:

- `dataset.name == "lens_sweep_v1"`.
- `dataset.output == "data/lens_sweep_v1.h5"`.
- `base_config == "configs/fdtd_lens.yaml"`.
- Expanded case count is `900`.
- Angle values are exactly `[0, 5, 10, ..., 70]`.
- Wavelength values are exactly `[0.95, 1.25, 1.55]`.
- Lens epsilon values are exactly `[2.4964]`.
- Aperture values are reproducible for a fixed seed and all lie in `[3.0, 4.2]`.
- The same 20 global aperture values are reused across all wavelength/angle combinations.
- Case order is aperture outer, wavelength middle, incident angle inner.

Run:

```bash
uv run pytest tests/test_batch_config.py -q
```

Expected: FAIL because `maxwell_fdtd.batch_config` does not exist.

- [ ] **Step 2: Add the batch YAML**

Use this concrete config:

```yaml
# configs/lens_sweep_v1.yaml
base_config: configs/fdtd_lens.yaml

dataset:
  name: lens_sweep_v1
  output: data/lens_sweep_v1.h5

sweep:
  lens.aperture_um:
    uniform:
      min: 3.0
      max: 4.2
      count: 20
      seed: 42

  source.wavelength_um:
    values: [0.95, 1.25, 1.55]

  source.incident_angle_deg:
    range:
      start: 0
      stop: 70
      step: 5

  materials.epsilon_lens:
    values: [2.4964]
```

- [ ] **Step 3: Implement typed batch config loading**

Implement `src/maxwell_fdtd/batch_config.py` with small dataclasses:

- `DatasetConfig`
- `UniformSweep`
- `RangeSweep`
- `ValueSweep`
- `BatchConfig`
- `ExpandedCase`

Required functions:

- `load_batch_config(path: str | Path) -> BatchConfig`
- `expand_batch_cases(batch: BatchConfig) -> list[ExpandedCase]`

Expansion requirements:

- Use `np.random.default_rng(seed).uniform(min, max, count)` for aperture.
- Preserve generated aperture order; do not sort unless a future decision changes this.
- Treat range `stop` as inclusive.
- Use dot paths for supported config fields.
- Reject unsupported dot paths with a clear `ValueError`.
- Keep `case_id` equal to the expanded list index.

- [ ] **Step 4: Run tests**

Run:

```bash
uv run pytest tests/test_batch_config.py -q
```

Expected: PASS.

---

### Task 2: Expand Cases Into Valid FDTDConfig Objects

**Files:**
- Modify: `src/maxwell_fdtd/batch_config.py`
- Modify: `tests/test_batch_config.py`

- [ ] **Step 1: Write failing tests for strict validation**

Add tests that:

- Convert expanded cases into concrete `FDTDConfig` objects.
- Assert every `lens_sweep_v1` case passes existing `validate_config`.
- Assert a deliberately invalid sweep, such as aperture above the allowed geometry range, raises before any simulation would run.
- Assert the error includes the `case_id` and changed parameter values.

Run:

```bash
uv run pytest tests/test_batch_config.py -q
```

Expected: FAIL because case materialization and strict validation are not implemented.

- [ ] **Step 2: Implement case materialization**

Add:

- `materialize_case_config(base: FDTDConfig, case: ExpandedCase) -> FDTDConfig`
- `materialize_and_validate_cases(base: FDTDConfig, cases: list[ExpandedCase]) -> list[FDTDConfig]`

Implementation notes:

- Existing config dataclasses are frozen; use `dataclasses.replace`.
- Only support the confirmed field paths initially:
  - `lens.aperture_um`
  - `source.wavelength_um`
  - `source.incident_angle_deg`
  - `materials.epsilon_lens`
- Call existing `validate_config` for every materialized case.
- Wrap validation failures with `case_id` and changed values.

- [ ] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_batch_config.py -q
```

Expected: PASS.

---

### Task 3: Add Multi-Case HDF5 Append Writer

**Files:**
- Modify: `src/maxwell_fdtd/hdf5.py`
- Modify: `tests/test_hdf5_schema.py`

- [ ] **Step 1: Write failing schema tests**

Add tests for a multi-case writer that:

- Creates `/case_id` with shape `[N_completed]`.
- Appends `/epsilon` as `[N_completed, Ny, Nx]`.
- Appends `/fields` as `[N_completed, 6, Ny, Nx]`.
- Appends `/wavelength_um` and `/incident_angle_deg` as `[N_completed]`.
- Appends `/lens_params/*`, `/simulation_params/*`, and `/material_params/*` as columnar datasets.
- Preserves file attrs:
  - `field_component_order`
  - `coordinate_unit`
  - `backend`
  - `simulation_dim`
  - `polarization`
- Rejects mismatched spatial shape or field channel shape on later appends.
- Does not create JSON metadata attrs.

Run:

```bash
uv run pytest tests/test_hdf5_schema.py -q
```

Expected: FAIL because the multi-case writer does not exist.

- [ ] **Step 2: Implement append-capable writer**

Add an HDF5 writer abstraction or functions, for example:

- `create_hdf5_dataset(path, first_epsilon, first_fields, first_metadata, planned_case_count)`
- `append_hdf5_case(path_or_handle, epsilon, fields, metadata)`

Acceptable simpler shape:

- Implement a context manager class `HDF5DatasetWriter`.
- On first append, create resizable datasets with current shape `0` and `maxshape=(planned_case_count, ...)`.
- For every successful case, resize datasets by one row and write the row.
- Keep dataset length equal to completed cases if the batch fails mid-run.

Metadata requirements:

- Store `case_id` top-level.
- Store per-case scalar values as columnar groups.
- Continue using `FIELD_COMPONENT_ORDER`.
- Reuse the existing single-case `write_hdf5_case` behavior where possible, but do not break existing single-case tests.

- [ ] **Step 3: Run schema tests**

Run:

```bash
uv run pytest tests/test_hdf5_schema.py -q
```

Expected: PASS.

---

### Task 4: Share Metadata Construction

**Files:**
- Modify: `src/maxwell_fdtd/generate.py`
- Modify: `src/maxwell_fdtd/hdf5.py` or create a small helper module if cleaner.
- Modify existing tests only as needed.

- [ ] **Step 1: Write or update tests for metadata consistency**

Add a test that confirms single-case and batch-case metadata include the same semantic fields:

- `wavelength_um`
- `incident_angle_deg`
- `lens_params`
- `simulation_params`
- `material_params`
- `coordinate_unit`
- `simulation_dim`
- `polarization`

Run:

```bash
uv run pytest tests/test_hdf5_schema.py tests/test_generate_cli.py -q
```

Expected: FAIL if no shared helper exists.

- [ ] **Step 2: Extract metadata helper**

Create a helper such as:

- `metadata_for_config(config: FDTDConfig, *, case_id: int | None = None) -> dict`

Requirements:

- Preserve existing single-case output.
- Include resolved source position.
- Include monitor type.
- Include `case_id` only for batch rows.

- [ ] **Step 3: Run tests**

Run:

```bash
uv run pytest tests/test_hdf5_schema.py tests/test_generate_cli.py -q
```

Expected: PASS.

---

### Task 5: Add Batch CLI With Dry Run

**Files:**
- Create: `src/maxwell_fdtd/generate_batch.py`
- Create: `tests/test_generate_batch_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Add tests that:

- `python -m maxwell_fdtd.generate_batch --help` exits `0`.
- Help text includes `--batch-config` and `--dry-run`.
- Dry run prints dataset name, output path, total case count, angle count, wavelength values, epsilon values, aperture range/count/seed, and first few cases.
- Dry run does not create the output HDF5.
- If output file already exists and not dry-run, CLI fails before invoking Meep.

Run:

```bash
uv run pytest tests/test_generate_batch_cli.py -q
```

Expected: FAIL because `generate_batch.py` does not exist.

- [ ] **Step 2: Implement CLI skeleton**

CLI:

```bash
python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml
python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run
```

No `--overwrite`, no `--resume`, no `--skip-invalid`.

Dry-run behavior:

- Load base config.
- Expand cases.
- Materialize and validate all cases.
- Print summary.
- Print first 5 cases.
- Exit without creating output or importing/running Meep.

Full-run preflight:

- Load base config.
- Expand cases.
- Materialize and validate all cases.
- If output path exists, raise a clear error before Meep.

- [ ] **Step 3: Add non-Meep full-run CLI test with monkeypatch**

Use monkeypatching to replace `run_and_extract_fields` with a fake that returns deterministic arrays. Use a tiny temporary batch config with 2-3 cases. Assert:

- HDF5 file is created.
- Shape row count matches tiny case count.
- `/case_id` is `[0, 1, ...]`.
- Parameter columns match expanded case order.

Run:

```bash
uv run pytest tests/test_generate_batch_cli.py -q
```

Expected: PASS.

---

### Task 6: Wire Full Batch Generation

**Files:**
- Modify: `src/maxwell_fdtd/generate_batch.py`
- Modify: tests as needed.

- [ ] **Step 1: Implement sequential full run**

Full-run algorithm:

1. Parse args.
2. Load `BatchConfig`.
3. Load base `FDTDConfig`.
4. Expand cases.
5. Materialize and validate all cases.
6. Check output path does not exist.
7. For each case in order:
   - Call `run_and_extract_fields(config)`.
   - Build row metadata with `case_id`.
   - Append row to the HDF5 dataset.
   - Print progress or use `tqdm`.
8. Print final output path and completed case count.

Important:

- Create the HDF5 file only after output existence check.
- Do not support partial-file recovery.
- If a simulation fails, let the exception fail the command; the partial HDF5 contains only completed rows.

- [ ] **Step 2: Run non-Meep test suite**

Run:

```bash
uv run pytest -q
```

Expected: PASS, except any PyMeep-specific tests should remain skipped when Meep is unavailable.

---

### Task 7: Update README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add docs for batch generation**

Document:

- The single-case command remains supported.
- The batch command:

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml
```

- Batch output is one HDF5 file.
- Per-case parameters are stored inside HDF5 columnar datasets.
- Output file existence is an error; delete it manually before regenerating.
- No resume and no overwrite in the first version.

- [ ] **Step 2: Run lightweight docs-adjacent checks**

Run:

```bash
uv run pytest tests/test_generate_batch_cli.py tests/test_hdf5_schema.py -q
```

Expected: PASS.

---

### Task 8: Real FDTD Verification

**Files:**
- No required code changes.

- [ ] **Step 1: Dry run in the FDTD environment**

Run:

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run
```

Expected:

- Reports `900` cases.
- Reports angle range `0..70` step `5`.
- Reports wavelengths `[0.95, 1.25, 1.55]`.
- Reports epsilon `[2.4964]`.
- Prints first cases in aperture -> wavelength -> incident-angle order.
- Does not create `data/lens_sweep_v1.h5`.

- [ ] **Step 2: Run a small temporary smoke batch before the full 900-case batch**

Create a temporary local config outside version control, such as `tmp/lens_sweep_smoke.yaml`, with:

- 1 aperture
- 1 wavelength
- 2 angles
- same base config
- output `data/lens_sweep_smoke.h5`

Run:

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config tmp/lens_sweep_smoke.yaml
```

Expected:

- Creates a 2-row HDF5.
- `/case_id == [0, 1]`.
- `/fields` shape is `[2, 6, Ny, Nx]`.
- `/epsilon` shape is `[2, Ny, Nx]`.

- [ ] **Step 3: Run the full batch only after smoke success**

Run:

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml
```

Expected:

- Creates `data/lens_sweep_v1.h5`.
- Contains 900 completed rows.
- Parameter columns match the expanded sweep.

---

## Final Verification Checklist

- [ ] `uv run pytest -q` passes in the non-Meep dev environment.
- [ ] `mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run` reports 900 cases and writes no HDF5.
- [ ] Small FDTD smoke batch succeeds in `maxwell-fdtd`.
- [ ] Full 900-case batch succeeds in `maxwell-fdtd`.
- [ ] Final HDF5 includes:
  - `/case_id` shape `[900]`
  - `/epsilon` shape `[900, Ny, Nx]`
  - `/fields` shape `[900, 6, Ny, Nx]`
  - `/wavelength_um` shape `[900]`
  - `/incident_angle_deg` shape `[900]`
  - `/lens_params/aperture_um` shape `[900]`
  - `/material_params/epsilon_lens` shape `[900]`
  - existing schema attrs from ADR-0003
- [ ] No `manifest.csv` is generated.
- [ ] Existing single-case command still works.

## Notes For Future Revisions

- If parallel generation becomes necessary, revisit direct-to-one-HDF5 writing. A per-case temporary-file strategy plus final merge may be safer.
- If resume or overwrite is added, document the state model explicitly and consider an ADR only if the behavior becomes a durable dataset contract.
- If random sampling grows beyond aperture, consider adding a named sampling strategy term to `CONTEXT.md`.
