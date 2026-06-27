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
mamba env create --strict-channel-priority -f envs/train.yml
```

For NVIDIA GPU training, verify that the installed PyTorch build can see CUDA:

```bash
mamba run -n maxwell-train python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Generate One Case

```bash
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate --config configs/fdtd_lens.yaml --output data/lens_case.h5
```

## Generate A Parameter Sweep Batch

The batch command expands a controlled parameter sweep into multiple simulation
cases and writes them to one multi-case HDF5 file. Per-case parameters are stored
as columnar HDF5 datasets inside the file; no external manifest is produced.

```bash
# Expand and validate cases, print a summary, and exit without running Meep:
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml --dry-run

# Run the full batch:
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate_batch --batch-config configs/lens_sweep_v1.yaml
```

Notes for the first version:

- Batch output is a single HDF5 file (`data/lens_sweep_v1.h5`).
- If the output file already exists, the command fails before invoking Meep. Delete the file manually before regenerating.
- There is no `--overwrite` and no `--resume`. If a simulation fails mid-batch, the partial HDF5 contains only the completed cases.

## Train A Surrogate

The first training CLI runs a U-Net supervised baseline by default (`lambda_physics = 0`) with an optional configurable Maxwell curl physics residual.
When PyTorch can see CUDA, training automatically runs on the GPU; otherwise it falls back to CPU.

```bash
mamba run -n maxwell-train python -m maxwell_train.train --config configs/train_unet_v1.yaml
```
