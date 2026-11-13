from __future__ import annotations

import torch
from torch import nn


class NoiseAwareFusion(nn.Module):
    """Fuse separated features with the original noisy spectrum.

    This module follows the thesis motivation: separated features reduce music
    interference, while the original spectrum may retain details lost by
    aggressive separation.
    """

    def __init__(
        self,
        n_freqs: int = 513,
        in_channels: int = 512,
        out_channels: int = 512,
    ) -> None:
        super().__init__()
        self.n_freqs = n_freqs
        self.noisy_compress = nn.Sequential(
            nn.Conv1d(2 * n_freqs, out_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(),
        )
        self.sep_project = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.attention = nn.Sequential(
            nn.Conv1d(2 * out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, separator_features: torch.Tensor, noisy_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if noisy_spec.ndim != 4 or noisy_spec.size(-1) != 2:
            raise ValueError("noisy_spec must have shape [batch, freq, time, 2]")
        if noisy_spec.size(1) != self.n_freqs:
            raise ValueError(f"expected {self.n_freqs} frequency bins, got {noisy_spec.size(1)}")

        noisy_flat = noisy_spec.permute(0, 3, 1, 2).flatten(1, 2)
        noisy_features = self.noisy_compress(noisy_flat)
        sep_features = self.sep_project(separator_features)
        if sep_features.size(-1) != noisy_features.size(-1):
            raise ValueError("separator and noisy features must have the same time length")

        gate = self.attention(torch.cat([sep_features, noisy_features], dim=1))
        fused = gate * sep_features + (1.0 - gate) * noisy_features
        return fused, gate

