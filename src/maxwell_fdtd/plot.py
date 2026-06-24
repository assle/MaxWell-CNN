from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg", force=True)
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
