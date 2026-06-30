# Evaluate masked residual before training with it

The first masked physics residual milestone will add a clean-interior residual as an evaluation metric before using it as the `lambda_physics` training loss. This separates two concerns that would otherwise be confounded: whether full-domain residuals are dominated by source-plane, monitor-edge, or material-interface artifacts, and whether changing the training objective improves the surrogate model. Existing supervised and physics-informed checkpoints should be compared with the masked metric first; only if that metric proves useful should it replace or augment the training-side physics loss.

## Considered Options

- Add masked physics residual as an evaluation metric first.
- Replace the training physics loss with masked physics residual immediately.

## Consequences

The next implementation should preserve current training-loss semantics and extend metrics/reporting first. Training-loss changes require a later decision after masked residual comparisons show whether nonzero-physics models are more Maxwell-consistent on clean-interior regions.
