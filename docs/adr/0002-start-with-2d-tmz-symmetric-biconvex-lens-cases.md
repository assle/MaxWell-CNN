# Start with 2D TMz symmetric biconvex lens cases

The first simulation scope is limited to 2D TMz cases for a symmetric biconvex dielectric lens. This keeps the geometry, source, and exported fields small enough to validate end to end before expanding to additional lens families, polarizations, materials, or 3D simulations.

## Considered Options

- Start with one constrained 2D TMz biconvex-lens scope.
- Generalize immediately to multiple geometries and polarizations.
- Start directly with 3D simulations.

## Consequences

The first dataset exports `Hx`, `Hy`, and `Ez` rather than a general field-component set.
