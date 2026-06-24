# src/maxwell_fdtd/meep_backend.py
"""Meep FDTD backend for the 2D biconvex lens.

All ``import meep`` calls are deferred into the function bodies so this module
imports cleanly on machines without PyMeep (e.g. the dev environment). The
actual Meep run is exercised only where PyMeep is installed (Step 5, the
``maxwell-fdtd`` conda env); locally the Meep-backed test is skipped.
"""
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

    # --- Step 4: EXACT biconvex lens via a Python-side material function. ---
    # The brief's Step 3 draft approximated the lens with a rectangular mp.Block,
    # which is physically wrong for a biconvex lens. Instead we subclass
    # mp.material_function and override epsilon(self, r) so that Meep samples the
    # committed biconvex_mask at every grid point: epsilon_lens inside the mask,
    # epsilon_air outside. A single domain-covering mp.Block carries the material
    # function so it is evaluated everywhere; default_material stays a plain air
    # Medium (unused, since the block spans the whole cell).
    #
    # API UNCERTAINTY (cannot be verified without PyMeep installed): this uses
    # mp.material_function + epsilon(self, r), the most standard version-tolerant
    # mechanism for an exact, analytic material profile. The real verification is
    # deferred to Step 5 in the maxwell-fdtd conda env. Alternatives considered:
    #   * mp.MaterialGrid -- requires a precomputed epsilon array on a grid plus a
    #     material_grid-aware geometry; more moving parts and a coarser (grid-based)
    #     boundary than the analytic mask.
    #   * Passing this instance as default_material directly -- also valid, but the
    #     domain-covering Block + air default_material mirrors the brief's structure
    #     and keeps the air fallback explicit.
    # If mp.material_function's director/epsilon signature differs in the target
    # Meep version, Step 5 will surface it (the test asserts a real mp.Simulation
    # is built and the monitor box has positive size).
    class BiconvexMaterial(mp.material_function):
        """Exact biconvex dielectric profile sampled from biconvex_mask."""

        def __init__(self, lens_cfg, eps_lens, eps_air):
            super().__init__()
            self._lens = lens_cfg
            self._eps_lens = float(eps_lens)
            self._eps_air = float(eps_air)

        def epsilon(self, r):  # noqa: N803 - name prescribed by the Meep API
            # biconvex_mask operates on arrays; wrap the scalar point into (1, 1).
            x = np.asarray([[r.x]], dtype=np.float32)
            y = np.asarray([[r.y]], dtype=np.float32)
            inside = bool(biconvex_mask(x, y, self._lens)[0, 0])
            return self._eps_lens if inside else self._eps_air

    cell = mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, 0)
    pml_layers = [mp.PML(sim_cfg.pml_thickness_um)]
    lens_material = BiconvexMaterial(lens, config.materials.epsilon_lens, config.materials.epsilon_air)
    geometry = [
        mp.Block(
            center=mp.Vector3(0, 0, 0),
            size=mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, mp.inf),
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
