"""Compact U-Net-style CNN baseline surrogate.

Predicts the complete total steady-state complex field (6 channels: hx_real,
hx_imag, hy_real, hy_imag, ez_real, ez_imag) directly from the input channels.

Shape contract: accepts ``[B, in_channels, Ny, Nx]`` and returns
``[B, out_channels, Ny, Nx]`` with the output spatial size guaranteed to match
the input. Odd and non-power-of-two grids (e.g. the exported ``[122, 202]``
monitor region) are handled by interpolation-based upsampling and a final crop
to the input size, so there is no silent shape drift regardless of ``depth``.

Configurable by ``in_channels``, ``out_channels``, ``base_channels`` (width of
the first encoder) and ``depth`` (number of downsampling levels). Depends only
on PyTorch; must not import the Meep backend (ADR-0005).
"""
from __future__ import annotations

from torch import nn
import torch
import torch.nn.functional as F


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two Conv2d/BatchNorm2d/ReLU layers, the standard U-Net building block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Compact U-Net with ``depth`` downsampling levels and skip connections."""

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

        # Encoder: one conv block per level, widths double each level.
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_channels
        for level in range(depth):
            cur = base_channels * (2 ** level)
            self.encoders.append(_conv_block(prev, cur))
            self.pools.append(nn.MaxPool2d(2))
            prev = cur

        # Bottleneck at the bottom of the U.
        bottleneck_channels = base_channels * (2 ** depth)
        self.bottleneck = _conv_block(prev, bottleneck_channels)

        # Decoder: one upsample+conv block per level, mirroring the encoder.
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
        """Center-crop ``features`` to the spatial size of ``target``."""
        _, _, h, w = target.shape
        _, _, fh, fw = features.shape
        if fh == h and fw == w:
            return features
        top = (fh - h) // 2
        left = (fw - w) // 2
        return features[:, :, top : top + h, left : left + w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_h, input_w = x.shape[-2], x.shape[-1]

        # Encoder path: record each level's output for the skip connection.
        skips: list[torch.Tensor] = []
        feat = x
        for encoder, pool in zip(self.encoders, self.pools):
            feat = encoder(feat)
            skips.append(feat)
            feat = pool(feat)

        feat = self.bottleneck(feat)

        # Decoder path: upsample, concat the matching skip (cropped to fit), conv.
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            feat = F.interpolate(feat, scale_factor=2.0, mode="bilinear", align_corners=False)
            feat = upconv(feat)
            # Guard against any 1px rounding mismatch between upsample and skip.
            if feat.shape[-2:] != skip.shape[-2:]:
                feat = F.interpolate(
                    feat, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            skip = self._crop_to(skip, feat)
            feat = torch.cat([feat, skip], dim=1)
            feat = decoder(feat)

        feat = self.head(feat)

        # Final guarantee: output spatial size exactly matches the input, even for
        # odd / non-power-of-two grids and arbitrary depth.
        if feat.shape[-2:] != (input_h, input_w):
            feat = F.interpolate(
                feat, size=(input_h, input_w), mode="bilinear", align_corners=False
            )
        return feat
