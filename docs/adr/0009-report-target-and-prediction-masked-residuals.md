# Report target and prediction masked residuals

Masked physics residual reporting will include both the model prediction residual and the FDTD target-field residual under the same clean-interior mask. The target-field residual is the numerical floor of the current finite-difference residual implementation, so prediction residuals should be interpreted relative to it rather than as an absolute zero target.

## Considered Options

- Report only the model prediction masked residual.
- Report both model prediction and FDTD target masked residuals.

## Consequences

Metrics and summaries should name prediction and target residuals separately. A later training-loss change should avoid treating zero as the only meaningful masked-residual optimum until the target-field residual has been measured on the same dataset and mask settings.
