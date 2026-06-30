# Keep the first masked-residual report minimal

The first masked-residual ablation will report only `relative_field_error_median`, `relative_field_error_p90`, `full_domain_physics_residual`, `masked_pred_residual`, and `masked_target_residual`. It will not introduce a derived masked-residual ratio or hard acceptance threshold yet, because the next milestone should test whether clean-interior residuals are useful without turning the report into a separate metric-design exercise.

## Considered Options

- Report a minimal set of field-error and residual metrics.
- Add `masked_pred_residual / masked_target_residual` as a derived ratio.
- Define a hard masked-residual acceptance threshold in the first milestone.

## Consequences

The first implementation should keep summaries and plots focused on direct measured quantities. Derived ratios or hard thresholds require a later decision after the masked target residual distribution is understood.
