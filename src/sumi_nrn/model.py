"""Lightweight shared encoder-decoder for residual colorization refinement."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class NRNConfig:
    """Architecture configuration.

    Input channels are grayscale + RGB base prediction + edge map (5 total).
    The current three-level encoder requires height and width divisible by 8.
    """

    in_channels: int = 5
    out_channels: int = 3
    base_channels: int = 32
    gate_bias: float = 2.0

    def __post_init__(self) -> None:
        if self.in_channels != 5:
            raise ValueError("The current input contract requires exactly 5 channels.")
        if self.out_channels != 3:
            raise ValueError("The current residual head must produce 3 RGB channels.")
        if self.base_channels < 4:
            raise ValueError("base_channels must be >= 4.")


class ResidualBlock(nn.Module):
    """Two-convolution residual block with a projection when channels differ."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


def _groups(channels: int) -> int:
    """Choose a GroupNorm divisor that works for small channel counts."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SharedEncoderDecoderNRN(nn.Module):
    """Predict an RGB residual and confidence gate from a five-channel input."""

    def __init__(self, config: NRNConfig | None = None) -> None:
        super().__init__()
        self.config = config or NRNConfig()
        c = self.config.base_channels

        self.enc1 = ResidualBlock(self.config.in_channels, c)
        self.down1 = nn.Conv2d(c, c * 2, 3, stride=2, padding=1)
        self.enc2 = ResidualBlock(c * 2, c * 2)
        self.down2 = nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1)
        self.enc3 = ResidualBlock(c * 4, c * 4)
        self.down3 = nn.Conv2d(c * 4, c * 8, 3, stride=2, padding=1)
        self.bottleneck = ResidualBlock(c * 8, c * 8)

        self.up3 = nn.Conv2d(c * 8, c * 4, 1)
        self.dec3 = ResidualBlock(c * 8, c * 4)
        self.up2 = nn.Conv2d(c * 4, c * 2, 1)
        self.dec2 = ResidualBlock(c * 4, c * 2)
        self.up1 = nn.Conv2d(c * 2, c, 1)
        self.dec1 = ResidualBlock(c * 2, c)

        self.residual_head = nn.Conv2d(c, self.config.out_channels, 3, padding=1)
        self.gate_head = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, self.config.gate_bias)

    @staticmethod
    def _upsample(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return nn.functional.interpolate(
            x, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError("Expected input shaped [N, 5, H, W].")
        if x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError("Input height and width must be divisible by 8.")

        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.dec3(torch.cat((self._upsample(self.up3(b), e3), e3), dim=1))
        d2 = self.dec2(torch.cat((self._upsample(self.up2(d3), e2), e2), dim=1))
        d1 = self.dec1(torch.cat((self._upsample(self.up1(d2), e1), e1), dim=1))

        residual = self.residual_head(d1)
        gate = torch.sigmoid(self.gate_head(d1))
        return residual, gate
