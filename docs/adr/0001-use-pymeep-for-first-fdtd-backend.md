# Use PyMeep for the first FDTD backend

The first FDTD generator uses PyMeep as the simulation backend because it provides a mature open-source FDTD engine with Python bindings and supports the 2D lens simulations needed for the initial dataset. This avoids building a solver from scratch while still keeping the project scriptable for dataset generation.

## Considered Options

- Use PyMeep.
- Build a custom FDTD solver.
- Use a commercial solver workflow.

## Consequences

The FDTD environment is separate from the training environment because PyMeep is installed through conda-forge and may not be available on every training machine.
