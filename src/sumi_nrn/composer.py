"""Residual composition helpers."""

from __future__ import annotations

import torch


def compose_refinement(
    base_rgb: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """Apply a gated RGB residual while preserving exact identity at strength 0."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1.")
    if base_rgb.ndim != 4 or base_rgb.shape[1] != 3:
        raise ValueError("base_rgb must have shape [N, 3, H, W].")
    if residual.shape != base_rgb.shape:
        raise ValueError("residual must have the same shape as base_rgb.")
    if gate.ndim != 4 or gate.shape[0] != base_rgb.shape[0] or gate.shape[1] != 1:
        raise ValueError("gate must have shape [N, 1, H, W].")
    if gate.shape[-2:] != base_rgb.shape[-2:]:
        raise ValueError("gate and base_rgb spatial dimensions must match.")
    if strength == 0.0:
        return base_rgb
    return (base_rgb + strength * gate * residual).clamp(0.0, 1.0)
