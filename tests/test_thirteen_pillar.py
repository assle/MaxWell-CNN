"""十三柱光纤端面微透镜的非 Meep 单元测试（ADR-0019）。

覆盖柱宽分布对称性、几何合法性、采样可复现性、geometry_id 分组划分、
模型通道配置以及高斯光源分支（使用 fake meep）。不运行 Meep 仿真。
"""
from __future__ import annotations

import dataclasses
import math
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest

from maxwell_fdtd.config import LensConfig, load_config
from maxwell_fdtd.lens import (
    NUM_PILLARS,
    pillar_centers_y,
    pillar_widths,
    thirteen_pillar_mask,
    rasterize_epsilon,
)
from maxwell_fdtd.batch_config import (
    CoverageRange,
    CoverageSampling,
    expand_batch_cases,
    expand_coverage_cases,
    load_batch_config,
    materialize_and_validate_cases,
)
from maxwell_fdtd.hdf5 import HDF5DatasetWriter
from maxwell_train.config import load_train_config
from maxwell_train.splits import build_geometry_held_out_split, build_split
from maxwell_train.config import SplitConfig


# ---------------------------------------------------------------------------
# Pillar-width profile
# ---------------------------------------------------------------------------

def test_pillar_widths_count_is_thirteen():
    assert len(pillar_widths(0.10, 0.30)) == NUM_PILLARS == 13


def test_pillar_widths_symmetric_about_center():
    w = pillar_widths(0.10, 0.30)
    assert np.allclose(w, w[::-1])


def test_pillar_widths_center_is_min_outer_is_max():
    w = pillar_widths(0.10, 0.30)
    assert w[6] == pytest.approx(0.10)
    assert w[0] == pytest.approx(0.30)
    assert w[12] == pytest.approx(0.30)


def test_pillar_widths_equal_steps():
    w = pillar_widths(0.10, 0.30)
    # Steps from center outward should all be equal.
    left_half = w[6::-1]  # center -> outer (index 6,5,4,...,0)
    steps = np.diff(left_half)
    assert np.allclose(steps, steps[0])
    assert steps[0] == pytest.approx((0.30 - 0.10) / 6.0)


def test_pillar_centers_symmetric_and_centered():
    c = pillar_centers_y(0.80)
    assert len(c) == 13
    assert c[6] == pytest.approx(0.0)
    assert np.allclose(c, -c[::-1])
    assert c[0] == pytest.approx(-4.8)
    assert c[12] == pytest.approx(4.8)


# ---------------------------------------------------------------------------
# Thirteen-pillar mask
# ---------------------------------------------------------------------------

def _ref_lens(**kwargs):
    defaults = dict(
        lens_type="thirteen_pillar",
        pillar_min_width_um=0.10,
        pillar_max_width_um=0.30,
        pillar_length_um=1.50,
        pillar_pitch_um=0.80,
        fiber_end_anchor_x_um=-3.0,
    )
    defaults.update(kwargs)
    return LensConfig(**defaults)


def test_mask_is_symmetric_about_y_axis():
    lens = _ref_lens()
    # Use an arange-based grid so y is exactly symmetric about 0
    # (linspace can introduce sub-ULP asymmetry that flips boundary pixels).
    x = np.arange(-400, 401) * 0.01
    y = np.arange(-600, 601) * 0.01
    xx, yy = np.meshgrid(x, y)
    mask = thirteen_pillar_mask(xx, yy, lens)
    assert mask.any()
    assert np.array_equal(mask, np.flip(mask, axis=0))


def test_mask_uses_only_air_and_pillar_epsilon():
    lens = _ref_lens()
    eps = rasterize_epsilon(
        domain_size_x_um=11.55,
        domain_size_y_um=17.55,
        resolution=80,
        lens=lens,
        epsilon_air=1.0,
        epsilon_lens=2.4964,
    )
    assert set(np.unique(eps)).issubset({np.float32(1.0), np.float32(2.4964)})


def test_mask_pillars_start_at_anchor_and_extend_positive_x():
    lens = _ref_lens()
    # A horizontal slice through the center pillar (y=0).
    x = np.linspace(-5.0, 3.0, 8001)
    y = np.zeros_like(x)
    mask = thirteen_pillar_mask(x, y, lens)
    xs_inside = x[mask]
    assert float(xs_inside.min()) >= -3.0 - 0.01
    assert float(xs_inside.max()) <= -3.0 + 1.50 + 0.01


def test_mask_has_thirteen_pillars():
    """A vertical slice through the pillar length should hit exactly 13 segments."""
    lens = _ref_lens()
    x = np.full(20001, -2.5)  # inside the pillar length
    y = np.linspace(-6.0, 6.0, 20001)
    mask = thirteen_pillar_mask(x, y, lens)
    # Count transitions from False to True.
    transitions = np.diff(mask.astype(int))
    num_segments = int(np.sum(transitions == 1))
    assert num_segments == 13


def test_mask_pillar_gap_is_positive_air():
    """Between adjacent pillars there must be air (mask=False) at the pillar mid-length."""
    lens = _ref_lens()
    centers = pillar_centers_y(0.80)
    x_mid = np.array([-2.5])
    for i in range(12):
        gap_y = (centers[i] + centers[i + 1]) / 2.0
        y = np.array([gap_y])
        xx, yy = np.meshgrid(x_mid, y)
        mask = thirteen_pillar_mask(xx, yy, lens)
        assert not mask[0, 0], f"no air gap between pillar {i} and {i+1}"


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def test_thirteen_pillar_config_loads_and_validates():
    config = load_config("configs/thirteen_pillar_lens.yaml")
    assert config.lens.lens_type == "thirteen_pillar"
    assert config.source.source_type == "fiber_gaussian"
    assert config.source.mfd_um == pytest.approx(10.4)
    assert config.lens.fiber_end_anchor_x_um == pytest.approx(-3.0)


def test_rejects_min_width_greater_than_max_width(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 11.55
  domain_size_y_um: 17.55
  resolution: 80
  pml_thickness_um: 0.775
  simulation_time: 200
lens:
  lens_type: thirteen_pillar
  pillar_min_width_um: 0.35
  pillar_max_width_um: 0.30
  pillar_length_um: 1.50
  pillar_pitch_um: 0.80
  fiber_end_anchor_x_um: -3.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.4964
source:
  wavelength_um: 1.55
  source_type: fiber_gaussian
  mfd_um: 10.4
  amplitude: 1.0
  source_position_x_um: -3.2
monitor:
  type: full_domain
output:
  path: data/bad.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pillar_min_width_um must be <= pillar_max_width_um"):
        load_config(bad)


def test_rejects_pitch_not_greater_than_max_width(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 11.55
  domain_size_y_um: 17.55
  resolution: 80
  pml_thickness_um: 0.775
  simulation_time: 200
lens:
  lens_type: thirteen_pillar
  pillar_min_width_um: 0.10
  pillar_max_width_um: 0.30
  pillar_length_um: 1.50
  pillar_pitch_um: 0.25
  fiber_end_anchor_x_um: -3.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.4964
source:
  wavelength_um: 1.55
  source_type: fiber_gaussian
  mfd_um: 10.4
  amplitude: 1.0
  source_position_x_um: -3.2
monitor:
  type: full_domain
output:
  path: data/bad.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pillar_pitch_um must be > pillar_max_width_um"):
        load_config(bad)


def test_rejects_negative_pillar_dimension(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 11.55
  domain_size_y_um: 17.55
  resolution: 80
  pml_thickness_um: 0.775
  simulation_time: 200
lens:
  lens_type: thirteen_pillar
  pillar_min_width_um: -0.10
  pillar_max_width_um: 0.30
  pillar_length_um: 1.50
  pillar_pitch_um: 0.80
  fiber_end_anchor_x_um: -3.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.4964
source:
  wavelength_um: 1.55
  source_type: fiber_gaussian
  mfd_um: 10.4
  amplitude: 1.0
  source_position_x_um: -3.2
monitor:
  type: full_domain
output:
  path: data/bad.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pillar_min_width_um must be positive"):
        load_config(bad)


def test_rejects_fiber_gaussian_without_mfd(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
simulation:
  dimension: 2D
  unit: um
  domain_size_x_um: 11.55
  domain_size_y_um: 17.55
  resolution: 80
  pml_thickness_um: 0.775
  simulation_time: 200
lens:
  lens_type: thirteen_pillar
  pillar_min_width_um: 0.10
  pillar_max_width_um: 0.30
  pillar_length_um: 1.50
  pillar_pitch_um: 0.80
  fiber_end_anchor_x_um: -3.0
materials:
  epsilon_air: 1.0
  epsilon_lens: 2.4964
source:
  wavelength_um: 1.55
  source_type: fiber_gaussian
  amplitude: 1.0
  source_position_x_um: -3.2
monitor:
  type: full_domain
output:
  path: data/bad.h5
  field_components: [Hx, Hy, Ez]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mfd_um must be positive"):
        load_config(bad)


# ---------------------------------------------------------------------------
# Coverage sampling
# ---------------------------------------------------------------------------

_BATCH_CONFIG = Path("configs/thirteen_pillar_100.yaml")
_BASE_CONFIG = load_config("configs/thirteen_pillar_lens.yaml")


def test_coverage_sampling_produces_100_cases():
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    assert len(cases) == 100
    assert [c.case_id for c in cases] == list(range(100))


def test_coverage_sampling_is_reproducible():
    batch = load_batch_config(_BATCH_CONFIG)
    cases_a = expand_batch_cases(batch)
    cases_b = expand_batch_cases(batch)
    for a, b in zip(cases_a, cases_b):
        assert a.overrides == b.overrides
        assert a.geometry_id == b.geometry_id


def test_coverage_sampling_geometry_ids_match_case_ids():
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    assert all(c.geometry_id == c.case_id for c in cases)


def test_coverage_sampling_all_values_in_range():
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    for c in cases:
        assert 0.08 <= c.overrides["lens.pillar_min_width_um"] <= 0.12
        assert 0.24 <= c.overrides["lens.pillar_max_width_um"] <= 0.36
        assert 1.2 <= c.overrides["lens.pillar_length_um"] <= 1.8
        assert 0.64 <= c.overrides["lens.pillar_pitch_um"] <= 0.96


def test_coverage_sampling_all_geometries_valid():
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    configs = materialize_and_validate_cases(_BASE_CONFIG, cases)
    assert len(configs) == 100


def test_coverage_sampling_is_not_cartesian_product():
    """100 samples from 4 continuous ranges must be unique, not a grid product."""
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    tuples = set()
    for c in cases:
        t = tuple(round(v, 8) for v in c.overrides.values())
        tuples.add(t)
    # All 100 must be unique; a Cartesian product of small integer grids
    # would produce far fewer unique tuples.
    assert len(tuples) == 100


def test_coverage_sampling_lhs_stratification():
    """Each parameter should have roughly uniform coverage (one sample per LHS stratum)."""
    batch = load_batch_config(_BATCH_CONFIG)
    cases = expand_batch_cases(batch)
    # For each parameter, divide range into 10 bins and check each bin has ~10 samples.
    for param, lo, hi in [
        ("lens.pillar_min_width_um", 0.08, 0.12),
        ("lens.pillar_max_width_um", 0.24, 0.36),
    ]:
        values = np.array([c.overrides[param] for c in cases])
        bins = np.linspace(lo, hi, 11)
        counts, _ = np.histogram(values, bins=bins)
        # LHS guarantees exactly 10 per stratum for 100 samples / 10 strata.
        assert np.all(counts == 10), f"LHS stratification failed for {param}: {counts}"


# ---------------------------------------------------------------------------
# HDF5 geometry_id persistence
# ---------------------------------------------------------------------------

def _geom_metadata(case_id, geometry_id, **geom):
    defaults = dict(
        pillar_min_width_um=0.10,
        pillar_max_width_um=0.30,
        pillar_length_um=1.50,
        pillar_pitch_um=0.80,
    )
    defaults.update(geom)
    return {
        "case_id": case_id,
        "geometry_id": geometry_id,
        "wavelength_um": 1.55,
        "incident_angle_deg": 0.0,
        "lens_params": {"lens_type": "thirteen_pillar", **defaults},
        "simulation_params": {
            "domain_size_x_um": 11.55,
            "resolution": 80,
            "monitor_type": "full_domain",
        },
        "material_params": {"epsilon_air": 1.0, "epsilon_lens": 2.4964},
        "coordinate_unit": "um",
        "simulation_dim": "2D",
        "polarization": "TMz",
    }


def test_hdf5_writer_persists_geometry_id(tmp_path):
    out = tmp_path / "tp.h5"
    ny, nx = 16, 12
    with HDF5DatasetWriter(out, planned_case_count=2) as writer:
        for i in range(2):
            writer.append(
                epsilon=np.ones((ny, nx), dtype=np.float32),
                fields=np.zeros((6, ny, nx), dtype=np.float32),
                metadata=_geom_metadata(i, geometry_id=i),
            )
    with h5py.File(out, "r") as h5:
        assert "geometry_id" in h5
        assert list(h5["geometry_id"][:]) == [0, 1]
        assert h5["lens_params/pillar_min_width_um"][0] == np.float32(0.10)


def test_hdf5_writer_without_geometry_id_still_works(tmp_path):
    """Legacy metadata without geometry_id must not create the dataset."""
    out = tmp_path / "legacy.h5"
    ny, nx = 8, 10
    meta = _geom_metadata(0, geometry_id=0)
    del meta["geometry_id"]
    with HDF5DatasetWriter(out, planned_case_count=1) as writer:
        writer.append(
            epsilon=np.ones((ny, nx), dtype=np.float32),
            fields=np.zeros((6, ny, nx), dtype=np.float32),
            metadata=meta,
        )
    with h5py.File(out, "r") as h5:
        assert "geometry_id" not in h5


# ---------------------------------------------------------------------------
# Geometry-held-out split
# ---------------------------------------------------------------------------

def test_geometry_held_out_split_sizes():
    # 100 unique geometry_ids, each with 1 case.
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.arange(100, dtype=np.int64)
    split = build_geometry_held_out_split(
        case_ids=case_ids,
        geometry_ids=geometry_ids,
        test_fraction=0.1,
        validation_fraction=0.1,
        seed=42,
    )
    assert len(split.train) == 80
    assert len(split.validation) == 10
    assert len(split.test) == 10


def test_geometry_held_out_split_disjoint_geometries():
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.arange(100, dtype=np.int64)
    split = build_geometry_held_out_split(
        case_ids=case_ids,
        geometry_ids=geometry_ids,
        test_fraction=0.1,
        validation_fraction=0.1,
        seed=42,
    )
    train_geoms = set(geometry_ids[c] for c in split.train)
    val_geoms = set(geometry_ids[c] for c in split.validation)
    test_geoms = set(geometry_ids[c] for c in split.test)
    assert train_geoms.isdisjoint(val_geoms)
    assert train_geoms.isdisjoint(test_geoms)
    assert val_geoms.isdisjoint(test_geoms)


def test_geometry_held_out_split_complete():
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.arange(100, dtype=np.int64)
    split = build_geometry_held_out_split(
        case_ids=case_ids,
        geometry_ids=geometry_ids,
        test_fraction=0.1,
        validation_fraction=0.1,
        seed=42,
    )
    all_ids = set(split.train.tolist()) | set(split.validation.tolist()) | set(split.test.tolist())
    assert all_ids == set(range(100))


def test_geometry_held_out_split_deterministic():
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.arange(100, dtype=np.int64)
    a = build_geometry_held_out_split(
        case_ids=case_ids, geometry_ids=geometry_ids,
        test_fraction=0.1, validation_fraction=0.1, seed=42,
    )
    b = build_geometry_held_out_split(
        case_ids=case_ids, geometry_ids=geometry_ids,
        test_fraction=0.1, validation_fraction=0.1, seed=42,
    )
    np.testing.assert_array_equal(a.train, b.train)
    np.testing.assert_array_equal(a.test, b.test)


def test_geometry_held_out_groups_multiple_cases_per_geometry():
    """When multiple cases share a geometry_id, they must go to the same split."""
    # 20 geometries × 5 cases = 100 cases.
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.repeat(np.arange(20, dtype=np.int64), 5)
    split = build_geometry_held_out_split(
        case_ids=case_ids,
        geometry_ids=geometry_ids,
        test_fraction=0.1,
        validation_fraction=0.1,
        seed=42,
    )
    # 10% of 20 geoms = 2 test geoms × 5 cases = 10 test cases.
    assert len(split.test) == 10
    assert len(split.validation) == 10
    assert len(split.train) == 80
    # No geometry_id appears in two splits.
    def geoms(ids):
        return set(geometry_ids[list(ids)])
    assert geoms(split.train).isdisjoint(geoms(split.test))


def test_build_split_dispatches_to_geometry_held_out():
    case_ids = np.arange(100, dtype=np.int64)
    geometry_ids = np.arange(100, dtype=np.int64)
    cfg = SplitConfig(
        strategy="geometry_held_out",
        test_fraction=0.1,
        validation_fraction=0.1,
        seed=42,
    )
    split = build_split(case_ids=case_ids, geometry_ids=geometry_ids, split=cfg)
    assert len(split.test) == 10


def test_build_split_geometry_held_out_requires_geometry_ids():
    case_ids = np.arange(100, dtype=np.int64)
    cfg = SplitConfig(strategy="geometry_held_out", test_fraction=0.1, seed=42)
    with pytest.raises(ValueError, match="geometry_ids"):
        build_split(case_ids=case_ids, geometry_ids=None, split=cfg)


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

def test_direct_total_field_config_loads():
    config = load_train_config("configs/train_unet_direct_total_thirteen_pillar.yaml")
    assert config.split.strategy == "geometry_held_out"
    assert list(config.inputs.channels) == ["epsilon"]
    assert config.model.in_channels == 1
    assert config.model.out_channels == 6
    assert config.prediction_target == "total"
    assert "epsilon" in config.inputs.channels
    # No angle or incident prior channels.
    for ch in config.inputs.channels:
        assert "angle" not in ch
        assert "incident" not in ch


def test_direct_total_field_config_has_no_physics_loss():
    config = load_train_config("configs/train_unet_direct_total_thirteen_pillar.yaml")
    assert config.loss.physics_loss == "none"
    assert config.loss.lambda_physics == 0.0


# ---------------------------------------------------------------------------
# Meep backend: Gaussian source branch (non-Meep, fake meep)
# ---------------------------------------------------------------------------

class _FakeVector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeMedium:
    def __init__(self, *, epsilon):
        self.epsilon = epsilon


class _FakePML:
    def __init__(self, thickness):
        self.thickness = thickness


class _FakeContinuousSource:
    def __init__(self, *, frequency):
        self.frequency = frequency


class _FakeSource:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeSimulation:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeBlock:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _install_fake_meep():
    fake = types.ModuleType("meep")
    fake.Vector3 = _FakeVector3
    fake.Medium = _FakeMedium
    fake.PML = _FakePML
    fake.ContinuousSource = _FakeContinuousSource
    fake.Source = _FakeSource
    fake.Simulation = _FakeSimulation
    fake.Block = _FakeBlock
    fake.Ez = "Ez"
    fake.inf = float("inf")
    sys.modules["meep"] = fake
    return fake


@pytest.fixture
def fake_meep():
    _install_fake_meep()
    yield
    sys.modules.pop("meep", None)


def test_fiber_gaussian_source_has_gaussian_envelope_no_phase_ramp(fake_meep):
    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/thirteen_pillar_lens.yaml")
    simulation, _ = build_simulation(config)

    source = simulation.kwargs["sources"][0]
    amp_func = source.kwargs["amp_func"]
    # At y=0 the Gaussian envelope is 1.0 (no phase ramp).
    assert amp_func(_FakeVector3(0, 0, 0)) == pytest.approx(1.0)
    # At y=MFD/2=5.2 the envelope is exp(-1).
    val = amp_func(_FakeVector3(0, 5.2, 0))
    assert val == pytest.approx(math.exp(-1.0))
    # The envelope is real (no imaginary part from a phase ramp).
    assert val.imag == pytest.approx(0.0, abs=1e-12)


def test_fiber_gaussian_source_position_and_amplitude(fake_meep):
    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/thirteen_pillar_lens.yaml")
    simulation, _ = build_simulation(config)

    source = simulation.kwargs["sources"][0]
    assert source.kwargs["amplitude"] == 1.0
    assert source.kwargs["center"].x == pytest.approx(-3.2)
    assert source.kwargs["center"].y == pytest.approx(0.0)


def test_fiber_gaussian_k_point_is_normal_incidence(fake_meep):
    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/thirteen_pillar_lens.yaml")
    simulation, _ = build_simulation(config)

    k = simulation.kwargs["k_point"]
    # k along +x only (normal incidence, complex-field mode).
    assert k.x == pytest.approx(1.0)
    assert k.y == pytest.approx(0.0)


def test_thirteen_pillar_uses_geometry_blocks(fake_meep):
    """ADR-0019 + 方法 1：十三柱用 Meep 原生 Block 几何对象，而非逐像素 epsilon_func。

    每根柱子是一个轴对齐矩形 Block（透镜材质），背景为空气 default_material，
    无 epsilon_func，使 Meep 在 C++ 内构建结构并自动亚像素平滑（eps_averaging 默认
    True）。见 docs/reports/2026-07-13-fdtd-sample-generation-speedup.md。
    """
    from maxwell_fdtd.meep_backend import build_simulation

    config = load_config("configs/thirteen_pillar_lens.yaml")
    simulation, _ = build_simulation(config)

    # 十三柱走原生几何对象路径：无 epsilon_func，背景空气 default_material。
    assert simulation.kwargs["epsilon_func"] is None
    assert simulation.kwargs["default_material"].epsilon == config.materials.epsilon_air

    geometry = simulation.kwargs["geometry"]
    assert len(geometry) == 13

    expected_widths = pillar_widths(config.lens.pillar_min_width_um, config.lens.pillar_max_width_um)
    expected_centers = pillar_centers_y(config.lens.pillar_pitch_um)
    pillar_x_center = config.lens.fiber_end_anchor_x_um + config.lens.pillar_length_um / 2.0

    for block, width, cy in zip(geometry, expected_widths, expected_centers):
        # 每根柱子材质为透镜介电常数。
        assert block.kwargs["material"].epsilon == pytest.approx(config.materials.epsilon_lens)
        # x：固定长度 pillar_length，中心在锚点 + 长度/2。
        assert block.kwargs["size"].x == pytest.approx(config.lens.pillar_length_um)
        assert block.kwargs["center"].x == pytest.approx(pillar_x_center)
        # y：宽度与中心与 lens.pillar_widths / pillar_centers_y 一致。
        assert block.kwargs["size"].y == pytest.approx(float(width))
        assert block.kwargs["center"].y == pytest.approx(float(cy))

    # 中央柱（索引 6）最窄，外侧两根（索引 0/12）最宽。
    assert geometry[6].kwargs["size"].y == pytest.approx(config.lens.pillar_min_width_um)
    assert geometry[0].kwargs["size"].y == pytest.approx(config.lens.pillar_max_width_um)
