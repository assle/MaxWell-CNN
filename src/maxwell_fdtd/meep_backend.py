"""Meep FDTD backend for the 2D biconvex lens.

All ``import meep`` calls are deferred into the function bodies so this module
imports cleanly on machines without PyMeep (e.g. the dev environment). The
actual Meep run is exercised only where PyMeep is installed (Step 5, the
``maxwell-fdtd`` conda env); locally the Meep-backed test is skipped.
"""
from __future__ import annotations

import numpy as np

from maxwell_fdtd.config import FDTDConfig, resolved_source_position_x_um
from maxwell_fdtd.lens import biconvex_mask
from maxwell_fdtd.monitor import resolve_monitor_region


def build_simulation(config: FDTDConfig):
    import meep as mp

    sim_cfg = config.simulation
    lens = config.lens
    monitor_box = resolve_monitor_region(config.monitor, sim_cfg, lens)

    # --- EXACT biconvex lens via a Python-side epsilon function. ---
    # Meep 1.33 does not accept an ``mp.material_function`` instance as a Block
    # material (structure init raises "Expected a Medium, a Material Grid, a
    # function, or a filename"). The version-tolerant, runnable construction is a
    # plain ``epsilon_func`` sampled at every grid point: epsilon_lens inside the
    # committed biconvex_mask, epsilon_air outside. ``default_material`` stays a
    # plain air Medium as the fallback. This is the trusted single-case
    # construction semantics that batch generation reuses unchanged (ADR-0004).
    def epsilon_func(r) -> float:
        # biconvex_mask operates on arrays; wrap the scalar point into (1, 1).
        x = np.asarray([[r.x]], dtype=np.float32)
        y = np.asarray([[r.y]], dtype=np.float32)
        inside = bool(biconvex_mask(x, y, lens)[0, 0])
        return config.materials.epsilon_lens if inside else config.materials.epsilon_air

    cell = mp.Vector3(sim_cfg.domain_size_x_um, sim_cfg.domain_size_y_um, 0)
    pml_layers = [mp.PML(sim_cfg.pml_thickness_um)]
    frequency = 1.0 / config.source.wavelength_um
    theta = np.deg2rad(config.source.incident_angle_deg)
    k_point = mp.Vector3(np.cos(theta), np.sin(theta), 0)
    source_center_x = resolved_source_position_x_um(config)
    sources = [
        mp.Source(
            src=mp.ContinuousSource(frequency=frequency),
            component=mp.Ez,
            center=mp.Vector3(source_center_x, config.source.source_position_y_um, 0),
            size=mp.Vector3(0, sim_cfg.domain_size_y_um - 2 * sim_cfg.pml_thickness_um, 0),
            amplitude=config.source.amplitude,
        )
    ]
    simulation = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=[],
        sources=sources,
        resolution=sim_cfg.resolution,
        k_point=k_point,
        default_material=mp.Medium(epsilon=config.materials.epsilon_air),
        epsilon_func=epsilon_func,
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
