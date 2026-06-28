# Record training outputs as unique Training runs

Each training CLI invocation will create one unique, non-overwritten Training run directory instead of writing to reusable `checkpoint_dir` and `metrics_path` output slots. A Training run records source and resolved configs, manifest metadata, per-epoch split-level metrics, final summaries, `best_validation.pt`, `final.pt`, and derived plots so results remain traceable across code, dataset, model, and loss-weight changes.

## Considered Options

- Keep the original fixed `checkpoint_dir` and `metrics_path` outputs.
- Write one unique Training run directory per training invocation.
- Save per-case metrics by default.
- Save only split-level metrics by default.

## Consequences

Training configs will specify a run root rather than explicit checkpoint and metrics files; the old output fields are not part of the new contract. The best checkpoint is selected by validation `relative_field_error`, while test metrics are reserved for final reporting on `best_validation.pt` and `final.pt` and must not drive model selection. Split-level metrics are saved by default; per-case metric files are excluded from the first version to keep Training runs lightweight for large FDTD datasets.
