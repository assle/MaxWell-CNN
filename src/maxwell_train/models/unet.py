"""紧凑的 U-Net 风格 CNN 基线替代模型。

直接从输入通道预测完整的稳态复数场（6 个通道：hx_real、hx_imag、hy_real、
hy_imag、ez_real、ez_imag）。

形状契约：接受 ``[B, in_channels, Ny, Nx]``，返回 ``[B, out_channels, Ny, Nx]``，
输出空间尺寸保证与输入一致。奇数、非 2 的幂的网格（如导出的 ``[122, 202]``
监视区域）通过插值上采样加最终裁剪处理，因此任意 ``depth`` 下都不会出现
隐式形状漂移。

可配置项：``in_channels``、``out_channels``、``base_channels``（第一个 encoder
的宽度）、``depth``（下采样层数）。仅依赖 PyTorch；不得 import Meep 后端
（ADR-0005）。
"""
from __future__ import annotations

from torch import nn
import torch
import torch.nn.functional as F


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """两层 Conv2d/BatchNorm2d/ReLU，标准 U-Net 基本构建块。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """带 ``depth`` 层下采样与 skip connection 的紧凑 U-Net。"""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        base_channels: int,
        depth: int,
    ) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")

        self.depth = depth
        self.out_channels = out_channels

        # Encoder：每层一个 conv block，宽度逐层翻倍。
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_channels
        for level in range(depth):
            cur = base_channels * (2 ** level)
            self.encoders.append(_conv_block(prev, cur))
            self.pools.append(nn.MaxPool2d(2))
            prev = cur

        # U 形底部的 bottleneck。
        bottleneck_channels = base_channels * (2 ** depth)
        self.bottleneck = _conv_block(prev, bottleneck_channels)

        # Decoder：每层一个 upsample+conv block，与 encoder 对称。
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        next_channels = bottleneck_channels
        for level in reversed(range(depth)):
            cur = base_channels * (2 ** level)
            self.upconvs.append(nn.Conv2d(next_channels, cur, kernel_size=3, padding=1))
            self.decoders.append(_conv_block(cur * 2, cur))
            next_channels = cur

        self.head = nn.Conv2d(next_channels, out_channels, kernel_size=1)

    @staticmethod
    def _crop_to(features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """将 ``features`` 中心裁剪到 ``target`` 的空间尺寸。"""
        _, _, h, w = target.shape
        _, _, fh, fw = features.shape
        if fh == h and fw == w:
            return features
        top = (fh - h) // 2
        left = (fw - w) // 2
        return features[:, :, top : top + h, left : left + w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_h, input_w = x.shape[-2], x.shape[-1]

        # Encoder 路径：记录每层输出用于 skip connection。
        skips: list[torch.Tensor] = []
        feat = x
        for encoder, pool in zip(self.encoders, self.pools):
            feat = encoder(feat)
            skips.append(feat)
            feat = pool(feat)

        feat = self.bottleneck(feat)

        # Decoder 路径：上采样，拼接对应的 skip（裁剪到合适尺寸），再 conv。
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            feat = F.interpolate(feat, scale_factor=2.0, mode="bilinear", align_corners=False)
            feat = upconv(feat)
            # 防止上采样与 skip 之间出现 1 像素的舍入误差。
            if feat.shape[-2:] != skip.shape[-2:]:
                feat = F.interpolate(
                    feat, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            skip = self._crop_to(skip, feat)
            feat = torch.cat([feat, skip], dim=1)
            feat = decoder(feat)

        feat = self.head(feat)

        # 最终保证：即便网格为奇数 / 非 2 的幂、depth 任意，输出空间尺寸也严格匹配输入。
        if feat.shape[-2:] != (input_h, input_w):
            feat = F.interpolate(
                feat, size=(input_h, input_w), mode="bilinear", align_corners=False
            )
        return feat
