"""可视化单 case FDTD HDF5 样本的输入（材料图）与输出（复场）。

读取 :mod:`maxwell_fdtd.generate` 写出的单 case HDF5，绘制材料介电常数图
（模型输入）与 Hx/Hy/Ez 复场的实部/幅值（模型输出），并标注光纤端面锚点与
光源位置，便于直观检查一个仿真样本的结构。

用法::

    PYTHONPATH=src python -m scripts.visualize_single_case \
        --input data/thirteen_pillar_small.h5 \
        --output images/thirteen_pillar_small.png

本模块不 import Meep 后端，仅依赖 matplotlib 与 h5py。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIELD_CHANNELS = ("hx_real", "hx_imag", "hy_real", "hy_imag", "ez_real", "ez_imag")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize a single FDTD HDF5 sample.")
    parser.add_argument("--input", type=Path, required=True, help="Path to single-case HDF5.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
    return parser.parse_args()


def _domain_extent(h5: h5py.File) -> tuple[float, float, float, float]:
    """从 simulation_params 推导非 PML 有效区域的物理坐标范围 (xmin,xmax,ymin,ymax)。"""
    sim = h5["simulation_params"]
    dom_x = float(sim["domain_size_x_um"][0])
    dom_y = float(sim["domain_size_y_um"][0])
    pml = float(sim["pml_thickness_um"][0])
    return (-dom_x / 2 + pml, dom_x / 2 - pml, -dom_y / 2 + pml, dom_y / 2 - pml)


def _anchor_lines(h5: h5py.File) -> list[tuple[float, str]]:
    """返回 (x 坐标, 标签) 列表，用于在图上标注光纤端面与光源。"""
    lines: list[tuple[float, str]] = []
    lens = h5["lens_params"]
    if "fiber_end_anchor_x_um" in lens:
        lines.append((float(lens["fiber_end_anchor_x_um"][0]), "fiber end"))
    sim = h5["simulation_params"]
    if "source_position_x_um" in sim:
        lines.append((float(sim["source_position_x_um"][0]), "source"))
    return lines


def main() -> None:
    args = parse_args()
    with h5py.File(args.input, "r") as h5:
        epsilon = h5["epsilon"][0]  # (Ny, Nx)
        fields = h5["fields"][0]  # (6, Ny, Nx)
        extent = _domain_extent(h5)
        anchors = _anchor_lines(h5)
        wavelength = float(h5["wavelength_um"][0])

    hx = fields[0] + 1j * fields[1]
    hy = fields[2] + 1j * fields[3]
    ez = fields[4] + 1j * fields[5]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    panels = [
        ("epsilon (input)", epsilon, "viridis"),
        ("|Ez|", np.abs(ez), "magma"),
        ("Ez real", ez.real, "RdBu_r"),
        ("|Hx|", np.abs(hx), "magma"),
        ("|Hy|", np.abs(hy), "magma"),
        ("Ez imag", ez.imag, "RdBu_r"),
    ]

    for ax, (title, data, cmap) in zip(axes.flat, panels):
        vmax = np.abs(data).max()
        if cmap in ("RdBu_r",):
            im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        for x, label in anchors:
            ax.axvline(x, color="cyan", linestyle="--", linewidth=0.8, alpha=0.7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Single-case FDTD sample  |  {args.input.name}  |  wavelength={wavelength} um")
    out = args.output or args.input.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Wrote visualization: {out}")
    print(f"  epsilon shape={epsilon.shape}  unique={np.unique(epsilon)}")
    print(f"  fields shape={fields.shape}  channels={FIELD_CHANNELS}")


if __name__ == "__main__":
    main()
