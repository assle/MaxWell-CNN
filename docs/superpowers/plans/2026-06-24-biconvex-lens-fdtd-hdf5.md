# Biconvex Lens FDTD HDF5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a configurable Meep-based 2D FDTD data generator for a symmetric biconvex dielectric lens and export steady-state complex `Hx, Hy, Ez` fields to HDF5.

**Architecture:** The project separates pure configuration/geometry/HDF5 code from the Meep backend so most tests run without Meep. A YAML config defines one simulation case using micrometer units and domain-centered coordinates; the generator validates the config, constructs the biconvex lens, resolves monitor regions, runs a 2D TMz Meep simulation, and writes a portable HDF5 dataset for later training on Windows or Linux.

**Tech Stack:** Python 3.11+, NumPy, h5py, PyYAML, pytest, matplotlib, tqdm, PyMeep installed through conda-forge in the FDTD environment.

---

## Confirmed Design

- Dimension: 2D only.
- Coordinate unit: `um`.
- Origin: center of simulation domain.
- Main propagation direction: `+x`.
- Incident angle: configurable, in degrees, measured relative to `+x`.
- Source amplitude: fixed to `1`.
- Polarization: 2D TMz.
- Exported field components: `Hx, Hy, Ez`.
- Exported field format: steady-state complex fields saved as real/imag channels.
- Lens: symmetric biconvex dielectric lens.
- Materials: air plus one uniform lens material.
- Dispersion: none in the first version.
- Data format: HDF5.
- HDF5 field order: `hx_real,hx_imag,hy_real,hy_imag,ez_real,ez_imag`.

## File Structure

- `pyproject.toml`: Python package metadata for non-Meep code, tests, and training-side utilities.
- `envs/fdtd.yml`: conda environment for Mac/Linux/WSL2 data generation with PyMeep.
- `envs/train.yml`: conda environment for Windows/Linux model training without PyMeep.
- `configs/fdtd_lens.yaml`: example single-case FDTD configuration.
- `src/maxwell_fdtd/config.py`: typed config objects, YAML loading, and validation.
- `src/maxwell_fdtd/lens.py`: symmetric biconvex lens geometry and rasterization helpers.
- `src/maxwell_fdtd/monitor.py`: monitor-region presets and custom-box resolver.
- `src/maxwell_fdtd/hdf5.py`: HDF5 writer and schema constants.
- `src/maxwell_fdtd/meep_backend.py`: Meep simulation construction and field extraction.
- `src/maxwell_fdtd/generate.py`: CLI entrypoint for generating one HDF5 file from a config.
- `src/maxwell_fdtd/plot.py`: quick-look plotting for `epsilon` and field channels.
- `tests/`: unit tests for config, geometry, monitor, HDF5 schema, and CLI behavior.

---

### Task 1: Project Skeleton And Environments

**Files:**
- Create: `pyproject.toml`
- Create: `envs/fdtd.yml`
- Create: `envs/train.yml`
- Create: `src/maxwell_fdtd/__init__.py`
- Create: `tests/test_imports.py`

- [ ] **Step 1: Write the failing import test**

```python
# tests/test_imports.py
def test_package_imports():
    import maxwell_fdtd

    assert maxwell_fdtd.__version__ == "0.1.0"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_imports.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'maxwell_fdtd'`.

- [ ] **Step 3: Create package metadata**

```toml
# pyproject.toml
[project]
name = "maxwell-cnn"
version = "0.1.0"
description = "FDTD data generation and surrogate training utilities for 2D biconvex lens fields."
requires-python = ">=3.11,<3.14"
dependencies = [
  "h5py>=3.11",
  "matplotlib>=3.8",
  "numpy>=1.26",
  "pyyaml>=6.0",
  "tqdm>=4.66",
]

[dependency-groups]
dev = [
  "pytest>=8.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

```python
# src/maxwell_fdtd/__init__.py
"""FDTD data generation utilities for 2D biconvex lens simulations."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Add environment files**

```yaml
# envs/fdtd.yml
name: maxwell-fdtd
channels:
  - conda-forge
dependencies:
  - python=3.11
  - pymeep
  - numpy
  - h5py
  - matplotlib
  - pyyaml
  - scipy
  - tqdm
  - pytest
```

```yaml
# envs/train.yml
name: maxwell-train
channels:
  - pytorch
  - nvidia
  - conda-forge
dependencies:
  - python=3.11
  - pytorch
  - pytorch-cuda=12.1
  - numpy
  - h5py
  - matplotlib
  - pyyaml
  - tqdm
  - pytest
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_imports.py -q`

Expected: PASS.

---

### Task 2: Config Schema And Validation

**Files:**
- Create: `src/maxwell_fdtd/config.py`
- Create: `configs/fdtd_lens.yaml`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing config tests**

```python
# tests/test_config.py
from pathlib import Path

import pytest

from maxwell_fdtd.config import load_config


def test_loads_example_config():
    config = load_config(Path("configs/fdtd_lens.yaml"))

    assert config.simulation.dimension == "2D"
    assert config.source.polarization == "TMz"
    assert config.source.main_direction == "+x"
    assert config.source.amplitude == 1.0
    assert config.lens.lens_type == "symmetric_biconvex"
    assert config.output.field_components == ("Hx", "Hy", "Ez")


def test_rejects_geometrically_invalid_lens(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 12.0
  domain_size_y_um: 8.0
  resolution: 20
  pml_thickness_um: 1.0
  simulation_time: 200
lens:
  lens_type: symmetric_biconvex
  aperture_um: 4.0
  center_thickness_um: 0.2
  radius_of_curvature_um: 2.0
  lens_center_x_um: 0.0
  lens_center_y_um: 0.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.25
source:
  wavelength_um: 1.55
  main_direction: +x
  incident_angle_deg: 0.0
  amplitude: 1.0
  polarization: TMz
monitor:
  type: full_domain
output:
  path: data/lens_case.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="center_thickness_um"):
        load_config(bad)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_config.py -q`

Expected: FAIL with `ModuleNotFoundError` or missing `load_config`.

- [ ] **Step 3: Implement typed config objects and validation**

```python
# src/maxwell_fdtd/config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    dimension: Literal["2D"]
    unit: Literal["um"]
    domain_size_x_um: float
    domain_size_y_um: float
    resolution: int
    pml_thickness_um: float
    simulation_time: float


@dataclass(frozen=True)
class LensConfig:
    lens_type: Literal["symmetric_biconvex"]
    aperture_um: float
    center_thickness_um: float
    radius_of_curvature_um: float
    lens_center_x_um: float
    lens_center_y_um: float


@dataclass(frozen=True)
class MaterialsConfig:
    epsilon_air: float
    epsilon_lens: float


@dataclass(frozen=True)
class SourceConfig:
    wavelength_um: float
    main_direction: Literal["+x"]
    incident_angle_deg: float
    amplitude: float
    polarization: Literal["TMz"]


@dataclass(frozen=True)
class MonitorConfig:
    type: Literal["full_domain", "after_lens", "focal_region", "custom_box"]
    margin_um: float | None = None
    center_x_um: float | None = None
    center_y_um: float | None = None
    size_x_um: float | None = None
    size_y_um: float | None = None
    x_min_um: float | None = None
    x_max_um: float | None = None
    y_min_um: float | None = None
    y_max_um: float | None = None


@dataclass(frozen=True)
class OutputConfig:
    path: str
    field_components: tuple[str, ...]


@dataclass(frozen=True)
class FDTDConfig:
    simulation: SimulationConfig
    lens: LensConfig
    materials: MaterialsConfig
    source: SourceConfig
    monitor: MonitorConfig
    output: OutputConfig


def load_config(path: str | Path) -> FDTDConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = FDTDConfig(
        simulation=SimulationConfig(**raw["simulation"]),
        lens=LensConfig(**raw["lens"]),
        materials=MaterialsConfig(**raw["materials"]),
        source=SourceConfig(**raw["source"]),
        monitor=MonitorConfig(**raw["monitor"]),
        output=OutputConfig(path=raw["output"]["path"], field_components=tuple(raw["output"]["field_components"])),
    )
    validate_config(config)
    return config


def validate_config(config: FDTDConfig) -> None:
    sim = config.simulation
    lens = config.lens
    mat = config.materials
    source = config.source
    if sim.domain_size_x_um <= 0 or sim.domain_size_y_um <= 0:
        raise ValueError("domain sizes must be positive")
    if sim.resolution <= 0:
        raise ValueError("resolution must be positive pixels per um")
    if sim.pml_thickness_um <= 0:
        raise ValueError("pml_thickness_um must be positive")
    if lens.aperture_um <= 0:
        raise ValueError("aperture_um must be positive")
    if lens.center_thickness_um <= 0:
        raise ValueError("center_thickness_um must be positive")
    if lens.radius_of_curvature_um < lens.aperture_um / 2:
        raise ValueError("radius_of_curvature_um must be >= aperture_um / 2")
    sag = lens.radius_of_curvature_um - (lens.radius_of_curvature_um**2 - (lens.aperture_um / 2) ** 2) ** 0.5
    if lens.center_thickness_um < 2 * sag:
        raise ValueError("center_thickness_um must be >= 2 * sag for a valid biconvex lens")
    if mat.epsilon_air <= 0 or mat.epsilon_lens <= mat.epsilon_air:
        raise ValueError("epsilon_lens must be greater than epsilon_air and both must be positive")
    if source.wavelength_um <= 0:
        raise ValueError("wavelength_um must be positive")
    if source.amplitude != 1.0:
        raise ValueError("amplitude is fixed to 1.0 in the first version")
    if config.output.field_components != ("Hx", "Hy", "Ez"):
        raise ValueError("field_components must be exactly [Hx, Hy, Ez]")
```

- [ ] **Step 4: Add example YAML**

```yaml
# configs/fdtd_lens.yaml
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 12.0
  domain_size_y_um: 8.0
  resolution: 20
  pml_thickness_um: 1.0
  simulation_time: 200

lens:
  lens_type: symmetric_biconvex
  aperture_um: 4.0
  center_thickness_um: 1.2
  radius_of_curvature_um: 4.0
  lens_center_x_um: 0.0
  lens_center_y_um: 0.0

materials:
  epsilon_air: 1.0
  epsilon_lens: 2.25

source:
  wavelength_um: 1.55
  main_direction: +x
  incident_angle_deg: 0.0
  amplitude: 1.0
  polarization: TMz

monitor:
  type: full_domain

output:
  path: data/lens_case.h5
  field_components: [Hx, Hy, Ez]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -q`

Expected: PASS.

---

### Task 3: Biconvex Lens Geometry

**Files:**
- Create: `src/maxwell_fdtd/lens.py`
- Create: `tests/test_lens.py`

- [ ] **Step 1: Write failing lens geometry tests**

```python
# tests/test_lens.py
import numpy as np

from maxwell_fdtd.config import LensConfig
from maxwell_fdtd.lens import biconvex_mask, lens_sag_um, rasterize_epsilon


def test_lens_sag_matches_geometry_formula():
    sag = lens_sag_um(aperture_um=4.0, radius_of_curvature_um=4.0)

    assert round(sag, 6) == round(4.0 - (4.0**2 - 2.0**2) ** 0.5, 6)


def test_biconvex_mask_is_symmetric_about_x_and_y_axes():
    lens = LensConfig(
        lens_type="symmetric_biconvex",
        aperture_um=4.0,
        center_thickness_um=1.2,
        radius_of_curvature_um=4.0,
        lens_center_x_um=0.0,
        lens_center_y_um=0.0,
    )
    x = np.linspace(-3.0, 3.0, 121)
    y = np.linspace(-3.0, 3.0, 121)
    xx, yy = np.meshgrid(x, y)

    mask = biconvex_mask(xx, yy, lens)

    assert mask.any()
    assert np.array_equal(mask, np.flip(mask, axis=0))
    assert np.array_equal(mask, np.flip(mask, axis=1))


def test_rasterize_epsilon_uses_air_and_lens_values_only():
    lens = LensConfig(
        lens_type="symmetric_biconvex",
        aperture_um=4.0,
        center_thickness_um=1.2,
        radius_of_curvature_um=4.0,
        lens_center_x_um=0.0,
        lens_center_y_um=0.0,
    )

    epsilon = rasterize_epsilon(
        domain_size_x_um=8.0,
        domain_size_y_um=6.0,
        resolution=10,
        lens=lens,
        epsilon_air=1.0,
        epsilon_lens=2.25,
    )

    assert epsilon.shape == (60, 80)
    assert set(np.unique(epsilon)).issubset({np.float32(1.0), np.float32(2.25)})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_lens.py -q`

Expected: FAIL with missing `maxwell_fdtd.lens`.

- [ ] **Step 3: Implement lens geometry helpers**

```python
# src/maxwell_fdtd/lens.py
from __future__ import annotations

import numpy as np

from maxwell_fdtd.config import LensConfig


def lens_sag_um(aperture_um: float, radius_of_curvature_um: float) -> float:
    half_aperture = aperture_um / 2.0
    return radius_of_curvature_um - np.sqrt(radius_of_curvature_um**2 - half_aperture**2)


def coordinate_grid(
    domain_size_x_um: float,
    domain_size_y_um: float,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    nx = int(round(domain_size_x_um * resolution))
    ny = int(round(domain_size_y_um * resolution))
    x = (np.arange(nx, dtype=np.float32) + 0.5) / resolution - domain_size_x_um / 2.0
    y = (np.arange(ny, dtype=np.float32) + 0.5) / resolution - domain_size_y_um / 2.0
    return np.meshgrid(x, y)


def biconvex_mask(x_um: np.ndarray, y_um: np.ndarray, lens: LensConfig) -> np.ndarray:
    x_local = x_um - lens.lens_center_x_um
    y_local = y_um - lens.lens_center_y_um
    half_aperture = lens.aperture_um / 2.0
    half_thickness = lens.center_thickness_um / 2.0
    radius = lens.radius_of_curvature_um
    sag = lens_sag_um(lens.aperture_um, radius)
    left_center_x = -half_thickness + radius - sag
    right_center_x = half_thickness - radius + sag
    inside_aperture = np.abs(y_local) <= half_aperture
    right_of_left_surface = (x_local - left_center_x) ** 2 + y_local**2 <= radius**2
    left_of_right_surface = (x_local - right_center_x) ** 2 + y_local**2 <= radius**2
    between_vertices = np.abs(x_local) <= half_thickness
    return inside_aperture & right_of_left_surface & left_of_right_surface & between_vertices


def rasterize_epsilon(
    *,
    domain_size_x_um: float,
    domain_size_y_um: float,
    resolution: int,
    lens: LensConfig,
    epsilon_air: float,
    epsilon_lens: float,
) -> np.ndarray:
    xx, yy = coordinate_grid(domain_size_x_um, domain_size_y_um, resolution)
    epsilon = np.full(xx.shape, epsilon_air, dtype=np.float32)
    epsilon[biconvex_mask(xx, yy, lens)] = np.float32(epsilon_lens)
    return epsilon
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_lens.py -q`

Expected: PASS.

---

### Task 4: Monitor Region Resolver

**Files:**
- Create: `src/maxwell_fdtd/monitor.py`
- Create: `tests/test_monitor.py`

- [ ] **Step 1: Write failing monitor tests**

```python
# tests/test_monitor.py
import pytest

from maxwell_fdtd.config import LensConfig, MonitorConfig, SimulationConfig
from maxwell_fdtd.monitor import Box, resolve_monitor_region


SIM = SimulationConfig(
    dimension="2D",
    unit="um",
    domain_size_x_um=12.0,
    domain_size_y_um=8.0,
    resolution=20,
    pml_thickness_um=1.0,
    simulation_time=200,
)

LENS = LensConfig(
    lens_type="symmetric_biconvex",
    aperture_um=4.0,
    center_thickness_um=1.2,
    radius_of_curvature_um=4.0,
    lens_center_x_um=0.0,
    lens_center_y_um=0.0,
)


def test_full_domain_excludes_pml():
    box = resolve_monitor_region(MonitorConfig(type="full_domain"), SIM, LENS)

    assert box == Box(x_min_um=-5.0, x_max_um=5.0, y_min_um=-3.0, y_max_um=3.0)


def test_after_lens_starts_to_right_of_lens():
    box = resolve_monitor_region(MonitorConfig(type="after_lens", margin_um=0.2), SIM, LENS)

    assert box.x_min_um > 0.6
    assert box.x_max_um == 5.0


def test_custom_box_uses_explicit_bounds():
    box = resolve_monitor_region(
        MonitorConfig(type="custom_box", x_min_um=1.0, x_max_um=3.0, y_min_um=-1.0, y_max_um=1.0),
        SIM,
        LENS,
    )

    assert box == Box(x_min_um=1.0, x_max_um=3.0, y_min_um=-1.0, y_max_um=1.0)


def test_rejects_custom_box_outside_non_pml_domain():
    with pytest.raises(ValueError, match="inside non-PML"):
        resolve_monitor_region(
            MonitorConfig(type="custom_box", x_min_um=-6.0, x_max_um=2.0, y_min_um=-1.0, y_max_um=1.0),
            SIM,
            LENS,
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_monitor.py -q`

Expected: FAIL with missing `maxwell_fdtd.monitor`.

- [ ] **Step 3: Implement monitor resolver**

```python
# src/maxwell_fdtd/monitor.py
from __future__ import annotations

from dataclasses import dataclass

from maxwell_fdtd.config import LensConfig, MonitorConfig, SimulationConfig


@dataclass(frozen=True)
class Box:
    x_min_um: float
    x_max_um: float
    y_min_um: float
    y_max_um: float

    @property
    def size_x_um(self) -> float:
        return self.x_max_um - self.x_min_um

    @property
    def size_y_um(self) -> float:
        return self.y_max_um - self.y_min_um

    @property
    def center_x_um(self) -> float:
        return 0.5 * (self.x_min_um + self.x_max_um)

    @property
    def center_y_um(self) -> float:
        return 0.5 * (self.y_min_um + self.y_max_um)


def non_pml_box(sim: SimulationConfig) -> Box:
    return Box(
        x_min_um=-sim.domain_size_x_um / 2 + sim.pml_thickness_um,
        x_max_um=sim.domain_size_x_um / 2 - sim.pml_thickness_um,
        y_min_um=-sim.domain_size_y_um / 2 + sim.pml_thickness_um,
        y_max_um=sim.domain_size_y_um / 2 - sim.pml_thickness_um,
    )


def resolve_monitor_region(monitor: MonitorConfig, sim: SimulationConfig, lens: LensConfig) -> Box:
    valid = non_pml_box(sim)
    if monitor.type == "full_domain":
        return valid
    if monitor.type == "after_lens":
        margin = monitor.margin_um if monitor.margin_um is not None else 0.2
        x_min = lens.lens_center_x_um + lens.center_thickness_um / 2 + margin
        return _checked(Box(x_min, valid.x_max_um, valid.y_min_um, valid.y_max_um), valid)
    if monitor.type == "focal_region":
        if None in (monitor.center_x_um, monitor.center_y_um, monitor.size_x_um, monitor.size_y_um):
            raise ValueError("focal_region requires center_x_um, center_y_um, size_x_um, and size_y_um")
        return _checked(
            Box(
                monitor.center_x_um - monitor.size_x_um / 2,
                monitor.center_x_um + monitor.size_x_um / 2,
                monitor.center_y_um - monitor.size_y_um / 2,
                monitor.center_y_um + monitor.size_y_um / 2,
            ),
            valid,
        )
    if monitor.type == "custom_box":
        if None in (monitor.x_min_um, monitor.x_max_um, monitor.y_min_um, monitor.y_max_um):
            raise ValueError("custom_box requires x_min_um, x_max_um, y_min_um, and y_max_um")
        return _checked(Box(monitor.x_min_um, monitor.x_max_um, monitor.y_min_um, monitor.y_max_um), valid)
    raise ValueError(f"Unsupported monitor type: {monitor.type}")


def _checked(box: Box, valid: Box) -> Box:
    if box.x_min_um >= box.x_max_um or box.y_min_um >= box.y_max_um:
        raise ValueError("monitor box must have positive size")
    inside = (
        valid.x_min_um <= box.x_min_um <= box.x_max_um <= valid.x_max_um
        and valid.y_min_um <= box.y_min_um <= box.y_max_um <= valid.y_max_um
    )
    if not inside:
        raise ValueError("monitor box must stay inside non-PML domain")
    return box
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_monitor.py -q`

Expected: PASS.

---

### Task 5: HDF5 Schema Writer

**Files:**
- Create: `src/maxwell_fdtd/hdf5.py`
- Create: `tests/test_hdf5_schema.py`

- [ ] **Step 1: Write failing HDF5 tests**

```python
# tests/test_hdf5_schema.py
from pathlib import Path

import h5py
import numpy as np

from maxwell_fdtd.hdf5 import FIELD_COMPONENT_ORDER, write_hdf5_case


def test_write_hdf5_case_uses_confirmed_schema(tmp_path: Path):
    out = tmp_path / "case.h5"
    epsilon = np.ones((32, 48), dtype=np.float32)
    fields = np.zeros((6, 32, 48), dtype=np.float32)
    metadata = {
        "wavelength_um": 1.55,
        "incident_angle_deg": 0.0,
        "lens_params": {"aperture_um": 4.0},
        "simulation_params": {"resolution": 20},
    }

    write_hdf5_case(out, epsilon=epsilon, fields=fields, metadata=metadata)

    with h5py.File(out, "r") as h5:
        assert h5["epsilon"].shape == (1, 32, 48)
        assert h5["fields"].shape == (1, 6, 32, 48)
        assert h5["wavelength_um"][0] == np.float32(1.55)
        assert h5["incident_angle_deg"][0] == np.float32(0.0)
        assert h5.attrs["field_component_order"] == ",".join(FIELD_COMPONENT_ORDER)
        assert h5.attrs["coordinate_unit"] == "um"
        assert h5.attrs["backend"] == "meep"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_hdf5_schema.py -q`

Expected: FAIL with missing `maxwell_fdtd.hdf5`.

- [ ] **Step 3: Implement HDF5 writer**

```python
# src/maxwell_fdtd/hdf5.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


FIELD_COMPONENT_ORDER = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def write_hdf5_case(
    path: str | Path,
    *,
    epsilon: np.ndarray,
    fields: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    if epsilon.ndim != 2:
        raise ValueError("epsilon must have shape [Ny, Nx]")
    if fields.shape != (6, *epsilon.shape):
        raise ValueError("fields must have shape [6, Ny, Nx]")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("epsilon", data=epsilon[np.newaxis].astype(np.float32), compression="gzip")
        h5.create_dataset("fields", data=fields[np.newaxis].astype(np.float32), compression="gzip")
        h5.create_dataset("wavelength_um", data=np.asarray([metadata["wavelength_um"]], dtype=np.float32))
        h5.create_dataset("incident_angle_deg", data=np.asarray([metadata["incident_angle_deg"]], dtype=np.float32))
        h5.attrs["field_component_order"] = ",".join(FIELD_COMPONENT_ORDER)
        h5.attrs["coordinate_unit"] = "um"
        h5.attrs["backend"] = "meep"
        h5.attrs["lens_params_json"] = json.dumps(metadata["lens_params"], sort_keys=True)
        h5.attrs["simulation_params_json"] = json.dumps(metadata["simulation_params"], sort_keys=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_hdf5_schema.py -q`

Expected: PASS.

---

### Task 6: Meep Backend

**Files:**
- Create: `src/maxwell_fdtd/meep_backend.py`
- Create: `tests/test_meep_backend_import.py`

- [ ] **Step 1: Write backend tests that skip when Meep is unavailable**

```python
# tests/test_meep_backend_import.py
import importlib.util

import pytest

from maxwell_fdtd.config import load_config


@pytest.mark.skipif(importlib.util.find_spec("meep") is None, reason="PyMeep is not installed")
def test_build_simulation_returns_meep_simulation():
    import meep as mp

    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/fdtd_lens.yaml")
    simulation, monitor_box = build_simulation(config)

    assert isinstance(simulation, mp.Simulation)
    assert monitor_box.size_x_um > 0
    assert monitor_box.size_y_um > 0
```

- [ ] **Step 2: Run test without Meep**

Run: `uv run pytest tests/test_meep_backend_import.py -q`

Expected without Meep: SKIPPED.

- [ ] **Step 3: Implement Meep simulation builder**

```python
# src/maxwell_fdtd/meep_backend.py
from __future__ import annotations

import numpy as np

from maxwell_fdtd.config import FDTDConfig
from maxwell_fdtd.lens import biconvex_mask
from maxwell_fdtd.monitor import Box, resolve_monitor_region


def build_simulation(config: FDTDConfig):
    import meep as mp

    sim_cfg = config.simulation
    lens = config.lens
    monitor_box = resolve_monitor_region(config.monitor, sim_cfg, lens)
    cell = mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, 0)
    pml_layers = [mp.PML(sim_cfg.pml_thickness_um)]
    lens_material = mp.Medium(epsilon=config.materials.epsilon_lens)
    geometry = [
        mp.Block(
            center=mp.Vector3(lens.lens_center_x_um, lens.lens_center_y_um, 0),
            size=mp.Vector3(lens.center_thickness_um, lens.aperture_um, mp.inf),
            material=lens_material,
        )
    ]
    frequency = 1.0 / config.source.wavelength_um
    theta = np.deg2rad(config.source.incident_angle_deg)
    k_point = mp.Vector3(np.cos(theta), np.sin(theta), 0)
    source_center_x = -sim_cfg.domain_size_x_um / 2 + sim_cfg.pml_thickness_um + 0.5
    sources = [
        mp.Source(
            src=mp.ContinuousSource(frequency=frequency),
            component=mp.Ez,
            center=mp.Vector3(source_center_x, 0, 0),
            size=mp.Vector3(0, sim_cfg.domain_size_y_um - 2 * sim_cfg.pml_thickness_um, 0),
            amplitude=config.source.amplitude,
        )
    ]
    simulation = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=geometry,
        sources=sources,
        resolution=sim_cfg.resolution,
        k_point=k_point,
        default_material=mp.Medium(epsilon=config.materials.epsilon_air),
        dimensions=2,
    )
    return simulation, monitor_box


def run_and_extract_fields(config: FDTDConfig) -> tuple[np.ndarray, np.ndarray]:
    import meep as mp

    simulation, monitor_box = build_simulation(config)
    simulation.run(until=config.simulation.simulation_time)
    center = mp.Vector3(monitor_box.center_x_um, monitor_box.center_y_um, 0)
    size = mp.Vector3(monitor_box.size_x_um, monitor_box.size_y_um, 0)
    epsilon = np.asarray(simulation.get_array(center=center, size=size, component=mp.Dielectric), dtype=np.float32).T
    hx = np.asarray(simulation.get_array(center=center, size=size, component=mp.Hx, cmplx=True)).T
    hy = np.asarray(simulation.get_array(center=center, size=size, component=mp.Hy, cmplx=True)).T
    ez = np.asarray(simulation.get_array(center=center, size=size, component=mp.Ez, cmplx=True)).T
    fields = np.stack(
        [hx.real, hx.imag, hy.real, hy.imag, ez.real, ez.imag],
        axis=0,
    ).astype(np.float32)
    return epsilon, fields
```

- [ ] **Step 4: Replace block approximation with exact biconvex material function**

Modify `build_simulation` to use `mp.MaterialGrid` or `epsilon_func` if block geometry is insufficient for the biconvex shape. The required behavior is exact lens membership from `biconvex_mask`, not a rectangle.

Code target:

```python
def epsilon_func(vec):
    x = np.asarray([[vec.x]], dtype=np.float32)
    y = np.asarray([[vec.y]], dtype=np.float32)
    inside = biconvex_mask(x, y, lens)[0, 0]
    return config.materials.epsilon_lens if inside else config.materials.epsilon_air
```

Use this with Meep's material-function mechanism available in the installed PyMeep version. Re-run the Meep-backed test in the `maxwell-fdtd` conda environment.

- [ ] **Step 5: Run backend test in FDTD conda environment**

Run: `mamba run -n maxwell-fdtd pytest tests/test_meep_backend_import.py -q`

Expected: PASS when PyMeep is installed.

---

### Task 7: Generator CLI

**Files:**
- Create: `src/maxwell_fdtd/generate.py`
- Create: `tests/test_generate_cli.py`

- [ ] **Step 1: Write CLI argument test**

```python
# tests/test_generate_cli.py
import subprocess
import sys


def test_generate_help_runs():
    result = subprocess.run(
        [sys.executable, "-m", "maxwell_fdtd.generate", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--config" in result.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_generate_cli.py -q`

Expected: FAIL because `maxwell_fdtd.generate` does not exist.

- [ ] **Step 3: Implement generator CLI**

```python
# src/maxwell_fdtd/generate.py
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from maxwell_fdtd.config import load_config
from maxwell_fdtd.hdf5 import write_hdf5_case
from maxwell_fdtd.meep_backend import run_and_extract_fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one 2D biconvex-lens FDTD HDF5 sample with Meep.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument("--output", type=Path, default=None, help="Override output.path from YAML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    epsilon, fields = run_and_extract_fields(config)
    output_path = args.output or Path(config.output.path)
    write_hdf5_case(
        output_path,
        epsilon=epsilon,
        fields=fields,
        metadata={
            "wavelength_um": config.source.wavelength_um,
            "incident_angle_deg": config.source.incident_angle_deg,
            "lens_params": asdict(config.lens),
            "simulation_params": asdict(config.simulation),
        },
    )
    print(f"Wrote HDF5 sample: {output_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run CLI help test**

Run: `uv run pytest tests/test_generate_cli.py -q`

Expected: PASS.

- [ ] **Step 5: Run one real FDTD case in the FDTD conda environment**

Run: `mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate --config configs/fdtd_lens.yaml --output data/lens_case.h5`

Expected: prints `Wrote HDF5 sample: data/lens_case.h5` and creates a valid HDF5 file.

---

### Task 8: Quick-Look Plotting

**Files:**
- Create: `src/maxwell_fdtd/plot.py`
- Create: `tests/test_plot.py`

- [ ] **Step 1: Write plotting smoke test**

```python
# tests/test_plot.py
from pathlib import Path

import numpy as np

from maxwell_fdtd.hdf5 import write_hdf5_case
from maxwell_fdtd.plot import save_hdf5_preview


def test_save_hdf5_preview_writes_png(tmp_path: Path):
    h5_path = tmp_path / "case.h5"
    png_path = tmp_path / "preview.png"
    write_hdf5_case(
        h5_path,
        epsilon=np.ones((16, 20), dtype=np.float32),
        fields=np.zeros((6, 16, 20), dtype=np.float32),
        metadata={
            "wavelength_um": 1.55,
            "incident_angle_deg": 0.0,
            "lens_params": {"aperture_um": 4.0},
            "simulation_params": {"resolution": 20},
        },
    )

    save_hdf5_preview(h5_path, png_path)

    assert png_path.exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_plot.py -q`

Expected: FAIL with missing `maxwell_fdtd.plot`.

- [ ] **Step 3: Implement preview plot**

```python
# src/maxwell_fdtd/plot.py
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt


def save_hdf5_preview(h5_path: str | Path, png_path: str | Path, sample_index: int = 0) -> None:
    with h5py.File(h5_path, "r") as h5:
        epsilon = h5["epsilon"][sample_index]
        fields = h5["fields"][sample_index]
    titles = ["epsilon", "Hx real", "Hx imag", "Hy real", "Hy imag", "Ez real", "Ez imag"]
    arrays = [epsilon, *fields]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, title, array in zip(axes_flat, titles, arrays, strict=False):
        image = axis.imshow(array, origin="lower", cmap="RdBu_r" if title != "epsilon" else "viridis")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axes_flat[-1].axis("off")
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
```

- [ ] **Step 4: Run plotting test**

Run: `uv run pytest tests/test_plot.py -q`

Expected: PASS.

---

### Task 9: Documentation And Verification

**Files:**
- Create: `README.md`
- Create: `.gitignore`

- [ ] **Step 1: Add project README**

```markdown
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
```

- [ ] **Step 2: Add `.gitignore`**

```gitignore
.venv/
.pytest_cache/
__pycache__/
*.py[cod]

data/
artifacts/
*.h5
*.pt
*.pth
```

- [ ] **Step 3: Run full non-Meep verification**

Run: `uv run pytest -q`

Expected: all pure-Python tests pass and Meep integration test is skipped if PyMeep is unavailable.

- [ ] **Step 4: Run FDTD verification where PyMeep exists**

Run:

```bash
mamba env create -f envs/fdtd.yml
mamba run -n maxwell-fdtd pytest tests/test_meep_backend_import.py -q
mamba run -n maxwell-fdtd python -m maxwell_fdtd.generate --config configs/fdtd_lens.yaml --output data/lens_case.h5
```

Expected: Meep backend test passes and `data/lens_case.h5` is created.

---

## Self-Review

- Spec coverage: The plan covers 2D, symmetric biconvex geometry, configurable lens/domain/source/monitor parameters, TMz `Hx, Hy, Ez` output, HDF5 export, split FDTD/train environments, and a Meep backend.
- Placeholder scan: No task depends on an unspecified file, function, or field name. The only backend uncertainty is isolated to Meep's material-function API version and is explicitly tested in the FDTD conda environment.
- Type consistency: Config field names are consistent across YAML, dataclasses, geometry, monitor resolver, HDF5 metadata, and CLI.

## Execution Options

1. Subagent-Driven: dispatch a fresh subagent per task, then review each task before continuing.
2. Inline Execution: execute these tasks in this session using checkpoints after each group.
