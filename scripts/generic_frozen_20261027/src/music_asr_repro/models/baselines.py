from __future__ import annotations

import torch
from torch import nn

from .dual_path_separator import ImplicitMusicEncoder, SeparatorOutput, apply_complex_mask
from .harmonic import HarmonicPitchEncoder


def init_identity_complex_mask_head(mask_head: nn.Conv1d) -> None:
    nn.init.zeros_(mask_head.weight)
    nn.init.zeros_(mask_head.bias)
    with torch.no_grad():
        mask_head.bias[0::2].fill_(1.0)


class SimpleComplexMaskSeparator(nn.Module):
    """Plain STFT complex-mask baseline without harmonic/subband branches."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.channels = channels
        self.n_freqs = n_fft // 2 + 1

        layers: list[nn.Module] = [
            nn.Conv1d(2 * self.n_freqs, channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
        ]
        for _ in range(max(0, num_layers - 1)):
            layers.extend(
                [
                    nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                    nn.GroupNorm(num_groups=8, num_channels=channels),
                    nn.SiLU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        self.mask_head = nn.Conv1d(channels, 2 * self.n_freqs, kernel_size=1)
        self._init_identity_mask()

    def _init_identity_mask(self) -> None:
        init_identity_complex_mask_head(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        if complex_spec.ndim != 4 or complex_spec.size(-1) != 2:
            raise ValueError("complex_spec must have shape [batch, freq, time, 2]")
        features = complex_spec.permute(0, 3, 1, 2).flatten(1, 2)
        hidden = self.encoder(features)
        mask = self.mask_head(hidden)
        mask = mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        mask = mask.transpose(1, 2)
        separated = apply_complex_mask(complex_spec, mask)
        empty = hidden.new_zeros(hidden.size(0), hidden.size(1), hidden.size(2))
        gate = hidden.new_zeros(hidden.size(0), 1, hidden.size(2))
        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=hidden,
            gate=gate,
            explicit_features=empty,
            implicit_features=empty,
        )


class NoHarmonicSeparator(nn.Module):
    """Ablation that removes the explicit harmonic path."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.channels = channels
        self.n_freqs = n_fft // 2 + 1
        self.implicit = ImplicitMusicEncoder(
            n_freqs=self.n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
            out_channels=channels,
        )
        self.mask_head = nn.Conv1d(channels, 2 * self.n_freqs, kernel_size=1)
        init_identity_complex_mask_head(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        implicit_features = self.implicit(complex_spec)
        mask = self.mask_head(implicit_features)
        mask = mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        mask = mask.transpose(1, 2)
        separated = apply_complex_mask(complex_spec, mask)
        explicit_features = implicit_features.new_zeros(implicit_features.shape)
        gate = implicit_features.new_zeros(implicit_features.size(0), 1, implicit_features.size(2))
        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=implicit_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
        )


class NoImplicitSeparator(nn.Module):
    """Ablation that removes the implicit subband path."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.channels = channels
        self.num_subbands = num_subbands
        self.n_freqs = n_fft // 2 + 1
        self.explicit = HarmonicPitchEncoder(sample_rate=sample_rate, n_fft=n_fft, out_channels=channels)
        self.mask_head = nn.Conv1d(channels, 2 * self.n_freqs, kernel_size=1)
        init_identity_complex_mask_head(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        explicit_features = self.explicit(complex_spec)
        mask = self.mask_head(explicit_features)
        mask = mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        mask = mask.transpose(1, 2)
        separated = apply_complex_mask(complex_spec, mask)
        implicit_features = explicit_features.new_zeros(explicit_features.shape)
        gate = explicit_features.new_ones(explicit_features.size(0), 1, explicit_features.size(2))
        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=explicit_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
        )


class NoFusionGateSeparator(nn.Module):
    """Ablation that keeps both paths but removes noise-aware gating."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.channels = channels
        self.n_freqs = n_fft // 2 + 1
        self.explicit = HarmonicPitchEncoder(sample_rate=sample_rate, n_fft=n_fft, out_channels=channels)
        self.implicit = ImplicitMusicEncoder(
            n_freqs=self.n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
            out_channels=channels,
        )
        self.mask_head = nn.Conv1d(2 * channels, 2 * self.n_freqs, kernel_size=1)
        init_identity_complex_mask_head(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        explicit_features = self.explicit(complex_spec)
        implicit_features = self.implicit(complex_spec)
        fusion_features = torch.cat([explicit_features, implicit_features], dim=1)
        mask = self.mask_head(fusion_features)
        mask = mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        mask = mask.transpose(1, 2)
        separated = apply_complex_mask(complex_spec, mask)
        gate = fusion_features.new_full((fusion_features.size(0), 1, fusion_features.size(2)), 0.5)
        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=fusion_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
        )
