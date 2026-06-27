# Export steady-state complex fields to HDF5

Simulation cases are exported as HDF5 files containing epsilon and steady-state complex field data, with complex fields represented as real-valued real/imag channels. This makes generated cases portable between the FDTD environment and training environments while preserving phase information needed by surrogate models.

Per-case scalar metadata is stored in columnar HDF5 parameter groups, such as `/lens_params/aperture_um` and `/simulation_params/resolution` with shape `[N]`, rather than as JSON metadata attributes. Multi-case files also store `case_id` as a stable row identifier aligned with the same row in `epsilon`, `fields`, and every columnar parameter dataset. Schema-wide constants that apply to every case in the file, such as `coordinate_unit`, `backend`, `simulation_dim`, `polarization`, and `field_component_order`, remain file-level HDF5 attributes. This keeps multi-case datasets easy to filter, batch, inspect, and load consistently during training without duplicating fixed schema information for every row.

## Considered Options

- Store HDF5 datasets with real/imag field channels.
- Store only field magnitudes.
- Store raw time-domain field histories.
- Store per-case parameters as columnar HDF5 datasets.
- Store per-case parameters as JSON attributes.
- Store schema-wide constants as file-level HDF5 attributes.

## Consequences

The dataset schema needs a stable field-channel order so downstream training code can interpret each exported channel consistently. Parameter groups also need stable per-parameter dataset names so downstream code can treat each simulation case as one row across aligned `[N]` arrays. Loader code should read per-case values from parameter groups and file-wide constants from attributes, rather than parsing JSON blobs.
