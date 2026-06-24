# MaxWell-CNN

This project generates 2D FDTD datasets for a symmetric biconvex dielectric lens and exports steady-state complex fields for later surrogate-model training.

## First FDTD Scope

- Backend: PyMeep
- Dimension: 2D
- Unit: um
- Coordinates: domain-centered
- Lens: symmetric biconvex
- Materials: air and one non-dispersive lens dielectric
- Source: TMz plane wave, main direction +x, amplitude 1
- Variable source condition: incident_angle_deg
- Exported fields: Hx, Hy, Ez as real/imag channels
- Data format: HDF5

## Environments

Create the FDTD environment on macOS, Linux, or WSL2:

```bash
mamba env create -f envs/fdtd.yml
```

Create the training environment on Windows or Linux:

```bash
mamba env create -f envs/train.yml
```

## Generate One Case

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate --config configs/fdtd_lens.yaml --output data/lens_case.h5
```
