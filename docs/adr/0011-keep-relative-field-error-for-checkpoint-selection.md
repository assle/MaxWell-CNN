# Keep relative field error for checkpoint selection

The masked-residual training milestone will keep selecting `best_validation.pt` by the lowest validation `relative_field_error_median`. Masked residuals may be used in the training loss and must be reported as physics-consistency metrics, but they will not become the first checkpoint-selection metric because the surrogate's primary job remains field prediction over the exported field channels.

## Considered Options

- Select checkpoints by validation `relative_field_error_median`.
- Select checkpoints by validation masked physics residual.
- Use a composite checkpoint-selection score in the first masked-residual milestone.

## Consequences

Reports can compare physics consistency across runs without changing the existing `best_validation.pt` meaning. Any later composite selection rule should be introduced explicitly after the masked-residual ablation shows the trade-off between field error and physics consistency.
