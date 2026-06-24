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
