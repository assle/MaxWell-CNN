# Configure clean-interior mask widths in physical units

Clean-interior mask exclusion widths will be exposed in micrometre units rather than grid-pixel counts. The project already defines simulation geometry, source placement, wavelength, aperture, PML thickness, and monitor regions in micrometres, so configuring `edge_exclusion_um`, `source_exclusion_um`, and `interface_exclusion_um` keeps masked physics residual semantics stable when `resolution` changes.

## Considered Options

- Configure clean-interior exclusion widths in micrometres and convert them to grid cells from each simulation case's resolution.
- Configure clean-interior exclusion widths directly in pixels.

## Consequences

Masked residual code must derive pixel bands from per-case metadata instead of treating mask widths as shape-only constants. Reports should describe mask widths in micrometres so experiments remain comparable across resolutions.
