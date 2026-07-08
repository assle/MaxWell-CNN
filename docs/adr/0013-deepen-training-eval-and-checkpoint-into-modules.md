# Deepen the training eval and checkpoint paths out of train.py

The training CLI's evaluation pass, checkpoint I/O, and physics-loss context lived as private functions in `train.py`, with the physics context (`wavelength_um`, `resolution`, `lambda_*`, `physics_loss`, mask) threaded through four signatures and the checkpoint payload dict re-typed separately in save and load. We split them into two deep modules — `Evaluator` (holds the physics context once and owns the eval/loss interface) and `checkpoint` (owns the checkpoint payload schema for save/load/rebuild) — leaving `train.py` as orchestration only.

## Considered Options

- Keep evaluation, checkpoint I/O, and loss as private functions in `train.py`, threading physics context through each signature and re-typing the payload in both save and load.
- Deepen them into two modules: `Evaluator` (physics context + eval/loss) and `checkpoint` (payload schema), so `train.py` orchestrates.

## Consequences

On the training side, `loss_components` is now reached only through `Evaluator.compute_loss`, so the loss context (`lambda_*`, `wavelength_um`, `resolution`, `physics_loss`) is defined in one place instead of four. The checkpoint is self-describing: `load_model_from_checkpoint` rebuilds the model from the checkpoint's own `model_config` and no longer takes an external config. White-box tests that intercept loss computation must patch the `evaluation` module rather than `train`. This is an internal refactor: the Training run output contract (ADR-0006) and the train/FDTD seam (ADR-0005) are unchanged.
