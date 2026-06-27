# Keep parameter sweep above the single-case FDTD path

Parameter sweep batch generation expands a base single-case configuration into validated simulation cases through explicit, whitelisted per-case parameter overrides, then calls the same field-extraction path used by single-case generation. Batch code owns config expansion and multi-case HDF5 organization, but it must not own or alter Meep simulation construction semantics; this keeps the already-validated single-case FDTD path as the physical source of truth.

## Considered Options

- Reuse the single-case field-extraction path from batch generation.
- Let batch generation construct or customize Meep simulations directly.
- Use explicit, whitelisted sweep overrides on top of a complete base config.
- Allow arbitrary YAML patches or templates in batch configs.

## Consequences

Backend behavior changes belong in the single-case FDTD path and need their own validation. Batch config changes should stay limited to supported per-case parameter fields; broader shape changes require an explicit config-model decision. Batch work should be verified at the orchestration boundary: expanded configs, shared metadata, shared field extraction, and multi-case HDF5 appends.

## Divergence Note (material_function vs epsilon_func)

The trusted single-case construction is pinned by `tests/test_meep_backend_semantics.py`. The Meep 1.33.0 API does not accept an `mp.material_function` instance as a `mp.Block` material: structure initialization raises `Expected a Medium, a Material Grid, a function, or a filename`. The chosen first-version construction is therefore a plain `epsilon_func` with `geometry=[]` and an air `default_material`, sampling `biconvex_mask` at every grid point (epsilon_lens inside, epsilon_air outside). Earlier drafts named `material_function` + a domain-covering `mp.Block` as the construction path; that path does not run on the installed Meep and is recorded here as superseded. If a future Meep version restores a working `material_function` material, revisit this note and the pinned regression test together rather than changing the construction path silently.
