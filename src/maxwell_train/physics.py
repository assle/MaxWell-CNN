"""TMz 稳态复数场的 Maxwell curl residual。

从导出的实/虚场通道重建复数 ``Hx``、``Hy``、``Ez``，用有限差分求一阶 Maxwell curl residual。残差在 FDTD 数据集的 **归一化训练单位**（CONTEXT.md: Normalized training units）下计算：微米坐标、Meep 风格 ``omega = 2*pi/lambda`` 频率、数据集的相对介电常数 ``epsilon``。不出现任何 SI 常数（epsilon0、mu0、c0）。

约定：时谐场用 ``exp(-i omega t)``，故 TMz 极化（场 ``Ez``、``Hx``、``Hy``，非磁性 ``mu = 1``）的频域 Maxwell curl 方程为：

    Faraday (x):   dEz/dy            =  i omega Hx
    Faraday (y):  -dEz/dx            =  i omega Hy
    Ampere  (z):   dHy/dx - dHx/dy   = -i omega epsilon Ez

残差把这三个关系的不平衡在导出 monitor 区域上叠加。**Clean-interior masking**（排除光源平面邻域、monitor 边界、材料界面带）推迟到后续 issue；第一版用 full-domain residual。

场值须以 **FDTD 原始尺度** 给出：若调用方已标准化预测，须先 ``inverse_transform``（见 ``FieldChannelStandardizer``）。本模块不得 import Meep 后端（ADR-0005）。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# HDF5 场通道契约（CONTEXT.md: Field channel order）。
_HX_REAL, _HX_IMAG, _HY_REAL, _HY_IMAG, _EZ_REAL, _EZ_IMAG = range(6)


def _width_um_to_cells(width_um: float, *, resolution: int) -> int:
    if width_um < 0:
        raise ValueError("mask exclusion widths must be non-negative")
    return int(math.ceil(float(width_um) * float(resolution)))


def build_clean_interior_mask(
    epsilon: torch.Tensor,
    *,
    resolution: int,
    source_position_x_um: float | torch.Tensor,
    edge_exclusion_um: float = 0.1,
    source_exclusion_um: float = 0.3,
    interface_exclusion_um: float = 0.1,
    min_valid_fraction: float = 0.01,
) -> torch.Tensor:
    """用于 clean-interior 物理残差评估的布尔全场掩膜。

    掩膜从 full-domain monitor 网格出发，排除 monitor 边缘带、光源平面邻域、材料界面带。宽度以微米给出，用该 case 的 Meep 分辨率（每微米像素数）换算。``epsilon`` 形状为 ``[B, Ny, Nx]`` 或 ``[Ny, Nx]``；返回形状与 batched/全场 epsilon 一致。
    """
    squeezed = False
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
        squeezed = True
    if epsilon.dim() != 3:
        raise ValueError(f"epsilon must have shape [B, Ny, Nx] or [Ny, Nx]; got {epsilon.shape}")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if not (0.0 <= min_valid_fraction <= 1.0):
        raise ValueError("min_valid_fraction must be in [0.0, 1.0]")

    batch, ny, nx = epsilon.shape
    edge_cells = _width_um_to_cells(edge_exclusion_um, resolution=resolution)
    source_cells = _width_um_to_cells(source_exclusion_um, resolution=resolution)
    interface_cells = _width_um_to_cells(interface_exclusion_um, resolution=resolution)

    mask = torch.ones((batch, ny, nx), dtype=torch.bool, device=epsilon.device)

    if edge_cells > 0:
        if edge_cells * 2 >= ny or edge_cells * 2 >= nx:
            mask[:] = False
        else:
            mask[:, :edge_cells, :] = False
            mask[:, -edge_cells:, :] = False
            mask[:, :, :edge_cells] = False
            mask[:, :, -edge_cells:] = False

    if source_cells > 0:
        x_um = (
            torch.arange(nx, dtype=torch.float32, device=epsilon.device)
            - (nx - 1) / 2.0
        ) / float(resolution)
        source_x = torch.as_tensor(
            source_position_x_um, dtype=torch.float32, device=epsilon.device
        ).reshape(-1)
        if source_x.numel() == 1:
            source_x = source_x.expand(batch)
        if source_x.numel() != batch:
            raise ValueError(
                f"source_position_x_um must be scalar or length {batch}; got {source_x.numel()}"
            )
        source_columns = torch.argmin(torch.abs(x_um[None, :] - source_x[:, None]), dim=1)
        cols = torch.arange(nx, device=epsilon.device)
        source_band = torch.abs(cols[None, :] - source_columns[:, None]) <= source_cells
        mask &= ~source_band[:, None, :]

    if interface_cells > 0:
        interface = torch.zeros_like(mask)
        changed_y = epsilon[:, 1:, :] != epsilon[:, :-1, :]
        interface[:, 1:, :] |= changed_y
        interface[:, :-1, :] |= changed_y
        changed_x = epsilon[:, :, 1:] != epsilon[:, :, :-1]
        interface[:, :, 1:] |= changed_x
        interface[:, :, :-1] |= changed_x
        kernel = 2 * interface_cells + 1
        interface_band = F.max_pool2d(
            interface.float().unsqueeze(1),
            kernel_size=kernel,
            stride=1,
            padding=interface_cells,
        ).squeeze(1) > 0
        mask &= ~interface_band

    valid_counts = mask.flatten(1).sum(dim=1)
    min_valid_points = max(1, int(math.ceil(ny * nx * min_valid_fraction)))
    if bool((valid_counts < min_valid_points).any()):
        raise ValueError(
            "clean-interior mask has too few valid points; reduce exclusion widths "
            f"or inspect source/interface geometry (minimum {min_valid_points})"
        )

    if squeezed:
        return mask.squeeze(0)
    return mask


def reconstruct_complex_fields(fields: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """从实值场张量重建复数 ``Hx``、``Hy``、``Ez``。

    ``fields`` 形状为 ``[B, 6, Ny, Nx]``（或 ``[6, Ny, Nx]``），通道顺序为 HDF5 的 ``hx_real, hx_imag, hy_real, hy_imag, ez_real, ez_imag``。返回三个 complex64 张量，形状 ``[B, Ny, Nx]``（或 ``[Ny, Nx]``）。
    """
    if fields.dim() == 3:
        hx = torch.complex(fields[_HX_REAL], fields[_HX_IMAG])
        hy = torch.complex(fields[_HY_REAL], fields[_HY_IMAG])
        ez = torch.complex(fields[_EZ_REAL], fields[_EZ_IMAG])
    elif fields.dim() == 4:
        hx = torch.complex(fields[:, _HX_REAL], fields[:, _HX_IMAG])
        hy = torch.complex(fields[:, _HY_REAL], fields[:, _HY_IMAG])
        ez = torch.complex(fields[:, _EZ_REAL], fields[:, _EZ_IMAG])
    else:
        raise ValueError(f"fields must have 3 or 4 dims; got {fields.dim()}")
    return hx.to(torch.complex64), hy.to(torch.complex64), ez.to(torch.complex64)


def finite_difference_x(f: torch.Tensor, *, dx: float) -> torch.Tensor:
    """沿最后（x）轴的中心有限差分：df/dx。

    接受形状 ``[..., Ny, Nx]`` 的实或复张量。返回 ``[..., Ny, Nx-2]``（x 两侧各缩一格）。
    """
    if f.shape[-1] < 3:
        raise ValueError(f"need at least 3 points along x; got {f.shape[-1]}")
    return (f[..., 2:] - f[..., :-2]) / (2.0 * dx)


def finite_difference_y(f: torch.Tensor, *, dy: float) -> torch.Tensor:
    """沿倒数第二（y）轴的中心有限差分：df/dy。

    接受形状 ``[..., Ny, Nx]`` 的实或复张量。返回 ``[..., Ny-2, Nx]``（y 两侧各缩一格）。
    """
    if f.shape[-2] < 3:
        raise ValueError(f"need at least 3 points along y; got {f.shape[-2]}")
    return (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * dy)


def maxwell_curl_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """归一化训练单位下的一阶 Maxwell curl residual（full-domain）。

    Args:
        fields: ``[B, 6, Ny, Nx]``（或 ``[6, Ny, Nx]``）raw-scale 实/虚场通道，调用前须去标准化。
        epsilon: ``[B, Ny, Nx]``（或 ``[Ny, Nx]``）相对介电常数图。
        wavelength_um: 光源波长（微米，背景介质约定）；``omega = 2*pi/lambda``。
        resolution: Meep 网格分辨率（每微米像素数）；``dx = dy = 1/resolution``。

    Returns:
        每个 batch 元素的均方残差幅度张量 ``[B]``（无 batch 时为标量）。越小越符合 Maxwell；均匀介质中的精确平面波解在有限差分离散误差内约为 0。
    """
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)

    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )

    residual_sq = _curl_residual_squared(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )

    per_batch = residual_sq.flatten(1).mean(dim=1)

    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def masked_maxwell_curl_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """仅在 clean-interior 掩膜点上聚合的 Maxwell curl residual。

    ``mask`` 是与 ``epsilon`` 同形 ``[B, Ny, Nx]``（或 ``[Ny, Nx]``）的布尔全场张量。有限差分残差位于公共内部 ``[1:-1, 1:-1]`` 区域，因此聚合前对掩膜做同样裁剪。
    """
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )
    if mask.shape != epsilon.shape:
        raise ValueError(f"mask {mask.shape} and epsilon {epsilon.shape} must match")

    residual_sq = _curl_residual_squared(
        fields,
        epsilon=epsilon,
        wavelength_um=wavelength_um,
        resolution=resolution,
    )
    interior_mask = mask[:, 1:-1, 1:-1].to(dtype=torch.bool, device=residual_sq.device)
    if interior_mask.shape != residual_sq.shape:
        raise ValueError(
            f"cropped mask {interior_mask.shape} and residual {residual_sq.shape} must match"
        )
    valid_counts = interior_mask.flatten(1).sum(dim=1)
    if bool((valid_counts == 0).any()):
        raise ValueError("clean-interior mask has no valid finite-difference residual points")
    masked_sum = (residual_sq * interior_mask).flatten(1).sum(dim=1)
    per_batch = masked_sum / valid_counts.to(dtype=residual_sq.dtype)

    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def _curl_residual_squared(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """公共 FD 内部上的逐格点平方 curl residual。"""
    dx = 1.0 / float(resolution)
    omega = 2.0 * math.pi / float(wavelength_um)
    # Meep 归一化单位：非磁性 mu = 1。
    hx, hy, ez = reconstruct_complex_fields(fields)
    eps = epsilon.to(torch.complex64)

    # 中心差分使被差分轴缩短 2 个格点（索引 i 处的导数用 i-1 与 i+1）。每个 curl
    # 关系在其被差分轴的内部 [1:-1] 上精确。把三者对齐到公共 [B, Ny-2, Nx-2]
    # 区域：对每个导数裁剪其非差分轴，对原始场裁剪两个轴。
    def _both(t: torch.Tensor) -> torch.Tensor:
        return t[:, 1:-1, 1:-1]

    def _x_only(t: torch.Tensor) -> torch.Tensor:  # derivative shrank y, crop x
        return t[:, :, 1:-1]

    def _y_only(t: torch.Tensor) -> torch.Tensor:  # derivative shrank x, crop y
        return t[:, 1:-1, :]

    # Faraday：i*omega*Hx = dEz/dy，i*omega*Hy = -dEz/dx
    dEz_dy = _x_only(finite_difference_y(ez, dy=dx))   # [B, Ny-2, Nx-2]
    dEz_dx = _y_only(finite_difference_x(ez, dx=dx))   # [B, Ny-2, Nx-2]

    r_hx = dEz_dy - 1j * omega * _both(hx)
    r_hy = -dEz_dx - 1j * omega * _both(hy)

    # Ampere：-i*omega*epsilon*Ez = dHy/dx - dHx/dy
    dHy_dx = _y_only(finite_difference_x(hy, dx=dx))   # [B, Ny-2, Nx-2]
    dHx_dy = _x_only(finite_difference_y(hx, dy=dx))   # [B, Ny-2, Nx-2]
    r_ez = dHy_dx - dHx_dy + 1j * omega * _both(eps) * _both(ez)

    # 三个 curl 关系上的 per-batch 均方幅度。
    residual_sq = (r_hx.abs() ** 2 + r_hy.abs() ** 2 + r_ez.abs() ** 2)
    return residual_sq


# ---------------------------------------------------------------------------
# issue #31：Ez 预测 + Faraday 推导结构改造
#
# WaveY-Net（arXiv:2203.01248）预测离面标量场、由 Yee 离散 Maxwell 定律推导其余
# 分量，使耦合关系恒等满足。MaxWell-CNN 是其对偶：网络只预测散射场 Ez（2 实通道），
# 由离散 Faraday 定律推导散射场 Hx/Hy。Maxwell 损失退化为预测 Ez 上的波方程残差
# （Ampere 一致性），ε-aware。详见 ADR-0018。
# ---------------------------------------------------------------------------


def _central_diff_x_full(f: torch.Tensor, *, dx: float) -> torch.Tensor:
    """沿 x 中心差分（内部 O(dx²)）+ 边界一阶（O(dx)），保持 ``[..., Ny, Nx]`` 全场尺寸。"""
    if f.shape[-1] < 2:
        raise ValueError(f"need at least 2 points along x; got {f.shape[-1]}")
    out = torch.empty_like(f)
    if f.shape[-1] >= 3:
        out[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / (2.0 * dx)
    out[..., 0] = (f[..., 1] - f[..., 0]) / dx
    out[..., -1] = (f[..., -1] - f[..., -2]) / dx
    return out


def _central_diff_y_full(f: torch.Tensor, *, dy: float) -> torch.Tensor:
    """沿 y 中心差分（内部 O(dy²)）+ 边界一阶（O(dy)），保持 ``[..., Ny, Nx]`` 全场尺寸。"""
    if f.shape[-2] < 2:
        raise ValueError(f"need at least 2 points along y; got {f.shape[-2]}")
    out = torch.empty_like(f)
    if f.shape[-2] >= 3:
        out[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * dy)
    out[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / dy
    out[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / dy
    return out


def faraday_derive_h_from_ez(
    ez: torch.Tensor,
    *,
    omega: float,
    resolution: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """由复 Ez 经离散 Faraday 定律推导散射/总场 Hx、Hy（issue #31）。

    Faraday（``exp(-i omega t)``、TMz、非磁性 ``mu = 1``）：

        ∂Ez/∂y  =  i omega Hx   ->   Hx = (-i/omega) ∂Ez/∂y
       -∂Ez/∂x  =  i omega Hy   ->   Hy =  (i/omega) ∂Ez/∂x

    连续 Faraday 不含 ``epsilon``（Ez 与其一阶导在 TMz 介质界面处连续，故推导 ε-free）；
    ε 的影响只进入二阶的波方程残差（:func:`ez_wave_residual`）。用中心差分（内部
    ``O(dx^2)``、边界一阶）保持全场 ``[Ny, Nx]`` 尺寸，使推导出的 H 可直接用于总场
    重构与评估。可微，保留 autograd 图。

    ``ez`` 为复张量 ``[B, Ny, Nx]``（或 ``[Ny, Nx]``）；返回同形复 ``(hx, hy)``。
    """
    squeezed = False
    if ez.dim() == 2:
        ez = ez.unsqueeze(0)
        squeezed = True
    if ez.dim() != 3:
        raise ValueError(f"ez must be [B, Ny, Nx] or [Ny, Nx]; got {ez.shape}")
    if not ez.is_complex():
        ez = ez.to(torch.complex64)
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if omega == 0.0:
        raise ValueError("omega must be non-zero")

    dx = 1.0 / float(resolution)
    omega = float(omega)
    dEz_dy = _central_diff_y_full(ez, dy=dx)
    dEz_dx = _central_diff_x_full(ez, dx=dx)
    hx = (-1j / omega) * dEz_dy
    hy = (1j / omega) * dEz_dx
    if squeezed:
        return hx.squeeze(0), hy.squeeze(0)
    return hx, hy


def _ez_wave_residual_squared(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """公共 FD 内部上的逐格点平方波方程残差。

    波方程（齐次、无源区）：``∇²Ez + omega² epsilon Ez = 0``，其中
    ``omega = 2*pi/lambda``（Meep 归一化单位，空气 ``k0 = omega``）。残差 ε-aware
    （逐格点 ``epsilon``），对应既有 Ampere curl residual（Faraday 已由构造恒等满足）。
    """
    dx = 1.0 / float(resolution)
    omega = 2.0 * math.pi / float(wavelength_um)
    _, _, ez = reconstruct_complex_fields(fields)
    eps = epsilon.to(torch.complex64)

    # 5-point Laplacian on interior [B, Ny-2, Nx-2]。
    lap = (
        ez[:, 2:, 1:-1] + ez[:, :-2, 1:-1]
        + ez[:, 1:-1, 2:] + ez[:, 1:-1, :-2]
        - 4.0 * ez[:, 1:-1, 1:-1]
    ) / (dx * dx)
    ez_int = ez[:, 1:-1, 1:-1]
    eps_int = eps[:, 1:-1, 1:-1]
    residual = lap + (omega ** 2) * eps_int * ez_int
    return residual.abs() ** 2


def ez_wave_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
) -> torch.Tensor:
    """预测 Ez 上的波方程残差（full-domain，issue #31 新物理标尺）。

    输入 6 通道 ``fields``（仅 Ez 通道参与），``epsilon`` ``[B, Ny, Nx]``。返回每个
    batch 元素的均方残差幅度 ``[B]``。真值 Ez 上近零（有效标尺，seam 3）。
    """
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )
    residual_sq = _ez_wave_residual_squared(
        fields, epsilon=epsilon, wavelength_um=wavelength_um, resolution=resolution
    )
    per_batch = residual_sq.flatten(1).mean(dim=1)
    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def masked_ez_wave_residual(
    fields: torch.Tensor,
    *,
    epsilon: torch.Tensor,
    wavelength_um: float,
    resolution: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """仅在 clean-interior 掩膜点上聚合的 Ez 波方程残差（issue #31 物理损失）。"""
    squeezed = False
    if fields.dim() == 3:
        fields = fields.unsqueeze(0)
        squeezed = True
    if epsilon.dim() == 2:
        epsilon = epsilon.unsqueeze(0)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    if fields.shape[0] != epsilon.shape[0]:
        raise ValueError(
            f"batch mismatch: fields {fields.shape[0]} vs epsilon {epsilon.shape[0]}"
        )
    if fields.shape[-2:] != epsilon.shape[-2:]:
        raise ValueError(
            f"spatial mismatch: fields {fields.shape[-2:]} vs epsilon {epsilon.shape[-2:]}"
        )
    if mask.shape != epsilon.shape:
        raise ValueError(f"mask {mask.shape} and epsilon {epsilon.shape} must match")

    residual_sq = _ez_wave_residual_squared(
        fields, epsilon=epsilon, wavelength_um=wavelength_um, resolution=resolution
    )
    interior_mask = mask[:, 1:-1, 1:-1].to(dtype=torch.bool, device=residual_sq.device)
    if interior_mask.shape != residual_sq.shape:
        raise ValueError(
            f"cropped mask {interior_mask.shape} and residual {residual_sq.shape} must match"
        )
    valid_counts = interior_mask.flatten(1).sum(dim=1)
    if bool((valid_counts == 0).any()):
        raise ValueError("clean-interior mask has no valid wave-equation residual points")
    masked_sum = (residual_sq * interior_mask).flatten(1).sum(dim=1)
    per_batch = masked_sum / valid_counts.to(dtype=residual_sq.dtype)
    if squeezed:
        return per_batch.squeeze(0)
    return per_batch


def reconstruct_total_from_ez(
    scattered_ez: torch.Tensor,
    calibrated_incident_ez: torch.Tensor,
    *,
    omega: float,
    resolution: int,
) -> torch.Tensor:
    """由预测散射场 Ez + 标定入射场 Ez 重构总场 6 通道（issue #31）。

    ``total_Ez = scattered_Ez + calibrated_incident_Ez``（复数相加）；
    ``total_Hx/Hy`` 由 ``total_Ez`` 经离散 Faraday 推导（:func:`faraday_derive_h_from_ez`），
    使 Faraday 耦合由构造恒等满足。入射场 H 先验与 Faraday 推导用同一离散约定
    （user story 10）：因 Faraday 线性，``Faraday(scattered_Ez) + Faraday(incident_Ez)
    = Faraday(total_Ez)``，故直接在 total_Ez 上推导即自洽，无需分别推导再加。

    ``scattered_ez`` / ``calibrated_incident_ez`` 为 2 通道实场 ``[B, 2, Ny, Nx]``
    （或 ``[2, Ny, Nx]``，ez_real, ez_imag）。返回 ``[B, 6, Ny, Nx]`` 实场
    （hx_re, hx_im, hy_re, hy_im, ez_re, ez_im）。可微，保留 autograd 图。
    """
    squeezed = False
    if scattered_ez.dim() == 3:
        scattered_ez = scattered_ez.unsqueeze(0)
        squeezed = True
    if calibrated_incident_ez.dim() == 3:
        calibrated_incident_ez = calibrated_incident_ez.unsqueeze(0)
    if scattered_ez.shape[-3] != 2 or calibrated_incident_ez.shape[-3] != 2:
        raise ValueError(
            "scattered_ez and calibrated_incident_ez must have 2 channels "
            f"(ez_real, ez_imag); got {scattered_ez.shape} and {calibrated_incident_ez.shape}"
        )
    if scattered_ez.shape != calibrated_incident_ez.shape:
        raise ValueError(
            f"scattered_ez {scattered_ez.shape} and calibrated_incident_ez "
            f"{calibrated_incident_ez.shape} must match"
        )

    sc_ez_c = torch.complex(scattered_ez[:, 0], scattered_ez[:, 1])
    inc_ez_c = torch.complex(calibrated_incident_ez[:, 0], calibrated_incident_ez[:, 1])
    total_ez = sc_ez_c + inc_ez_c
    total_hx, total_hy = faraday_derive_h_from_ez(
        total_ez, omega=omega, resolution=resolution
    )
    out = torch.stack(
        [
            total_hx.real, total_hx.imag,
            total_hy.real, total_hy.imag,
            total_ez.real, total_ez.imag,
        ],
        dim=1,
    ).to(torch.float32)
    if squeezed:
        return out.squeeze(0)
    return out
