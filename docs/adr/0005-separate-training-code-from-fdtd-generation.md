# Separate training code from FDTD generation

Training-side code will live in a separate package/module boundary from the FDTD data-generation code. The FDTD side owns simulation configuration, geometry, Meep execution, and HDF5 dataset generation; the training side owns HDF5 loading, input-channel construction, surrogate models, supervised losses, physics residuals, and evaluation. This follows the existing split between the FDTD environment and the training environment, keeping PyTorch training workflows from depending on the PyMeep backend.

## Considered Options

- Keep FDTD generation and surrogate training in one package.
- Put training code behind a separate package/module boundary.

## Consequences

Training tests and CLIs should not import the Meep backend. Shared contracts between the two sides should flow through the HDF5 schema and documented dataset metadata rather than direct coupling to simulation construction internals.
