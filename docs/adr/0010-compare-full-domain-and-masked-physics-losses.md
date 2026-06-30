# Compare full-domain and masked physics losses

The next physics-informed training milestone will compare three loss families instead of continuing to tune only `lambda_physics` on the existing full-domain residual: supervised-only `L_data`, full-domain physics-informed `L_data + lambda_full * L_full_domain_physics`, and masked physics-informed `L_data + lambda_masked * L_masked_physics`. This keeps the experiment interpretable by isolating whether clean-interior masking improves the physics constraint before combining full-domain and masked residual losses.

## Considered Options

- Continue sweeping only the existing full-domain `lambda_physics`.
- Compare supervised-only, full-domain physics-informed, and masked physics-informed loss families.
- Train with both full-domain and masked physics losses at the same time in the first masked-residual milestone.

## Consequences

The first masked-residual training configs should keep `lambda_full` and `lambda_masked` as separate alternatives rather than enabling both together by default. Reports should compare relative field error, full-domain physics residual, masked prediction residual, and masked target residual across the three loss families.
