from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .harmonic import HarmonicPitchEncoder, stft_bin_frequencies


@dataclass(frozen=True)
class SeparatorOutput:
    separated_spec: torch.Tensor
    mask: torch.Tensor
    fusion_features: torch.Tensor
    gate: torch.Tensor
    explicit_features: torch.Tensor
    implicit_features: torch.Tensor
    enhanced_spec: torch.Tensor | None = None
    residual_gate: torch.Tensor | None = None
    speech_preserve_gate: torch.Tensor | None = None
    raw_mask: torch.Tensor | None = None


def apply_complex_mask(complex_spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply a complex-valued mask to a complex spectrum stored as real/imag."""

    if complex_spec.shape != mask.shape:
        raise ValueError("complex_spec and mask must have the same shape")
    if complex_spec.size(-1) != 2:
        raise ValueError("complex tensors must store real/imag channels in the last dimension")
    real = complex_spec[..., 0] * mask[..., 0] - complex_spec[..., 1] * mask[..., 1]
    imag = complex_spec[..., 0] * mask[..., 1] + complex_spec[..., 1] * mask[..., 0]
    return torch.stack([real, imag], dim=-1)


def log_frequency_subbands(
    n_freqs: int = 513,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    num_subbands: int = 24,
) -> list[slice]:
    """Create non-empty logarithmic subband slices over one-sided STFT bins."""

    freqs = stft_bin_frequencies(sample_rate=sample_rate, n_fft=n_fft)
    positive = freqs[1:].clamp_min(1.0)
    edges = torch.logspace(
        torch.log10(positive.min()),
        torch.log10(positive.max()),
        steps=num_subbands + 1,
    )
    slices: list[slice] = []
    last_stop = 1
    for idx in range(num_subbands):
        start = int(torch.searchsorted(freqs, edges[idx], right=False).item())
        stop = int(torch.searchsorted(freqs, edges[idx + 1], right=True).item())
        start = max(start, last_stop)
        stop = max(stop, start + 1)
        stop = min(stop, n_freqs)
        slices.append(slice(start, stop))
        last_stop = stop
    if slices:
        slices[0] = slice(0, slices[0].stop)
        slices[-1] = slice(slices[-1].start, n_freqs)
    return slices


class ImplicitMusicEncoder(nn.Module):
    """Implicit music-scene robust path with subband convolutions and gating."""

    def __init__(
        self,
        n_freqs: int = 513,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        num_subbands: int = 24,
        hidden_channels: int = 128,
        out_channels: int = 256,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.subbands = log_frequency_subbands(
            n_freqs=n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
        )
        self.subband_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(2, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
                    nn.SiLU(),
                    nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1),
                    nn.SiLU(),
                )
                for _ in self.subbands
            ]
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels, max(8, hidden_channels // 16)),
            nn.ReLU(),
            nn.Linear(max(8, hidden_channels // 16), 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(len(self.subbands) * hidden_channels, out_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(),
        )

    def forward(self, complex_spec: torch.Tensor) -> torch.Tensor:
        if complex_spec.ndim != 4 or complex_spec.size(-1) != 2:
            raise ValueError("complex_spec must have shape [batch, freq, time, 2]")

        features = []
        for band_slice, conv in zip(self.subbands, self.subband_convs, strict=True):
            band = complex_spec[:, band_slice, :, :]
            band_summary = band.mean(dim=1).transpose(1, 2)
            feat = conv(band_summary)
            gate = self.gate(feat.mean(dim=-1)).unsqueeze(-1)
            features.append(feat * gate + feat)
        return self.fuse(torch.cat(features, dim=1))


class TemporalConvBlock(nn.Module):
    """Conv-TasNet-style dilated temporal block for the implicit path."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.PReLU(),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=hidden_channels,
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.PReLU(),
            nn.Conv1d(hidden_channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConvTasNetStyleImplicitMusicEncoder(nn.Module):
    """Subband implicit path with Conv-TasNet-style dilated TCN modeling."""

    def __init__(
        self,
        n_freqs: int = 513,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        num_subbands: int = 24,
        hidden_channels: int = 128,
        out_channels: int = 256,
        bottleneck_channels: int | None = None,
        kernel_size: int = 3,
        repeats: int = 3,
        blocks_per_repeat: int = 6,
    ) -> None:
        super().__init__()
        self.subbands = log_frequency_subbands(
            n_freqs=n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
        )
        bottleneck_channels = bottleneck_channels or out_channels
        self.band_encoder = nn.Sequential(
            nn.Conv1d(2 * len(self.subbands), bottleneck_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=bottleneck_channels),
            nn.PReLU(),
        )
        blocks: list[nn.Module] = []
        for _ in range(repeats):
            for block_idx in range(blocks_per_repeat):
                blocks.append(
                    TemporalConvBlock(
                        channels=bottleneck_channels,
                        hidden_channels=hidden_channels,
                        kernel_size=kernel_size,
                        dilation=2**block_idx,
                    )
                )
        self.tcn = nn.Sequential(*blocks)
        self.out = nn.Sequential(
            nn.Conv1d(bottleneck_channels, out_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(),
        )
        self.band_gate = nn.Sequential(
            nn.Conv1d(bottleneck_channels, len(self.subbands), kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, complex_spec: torch.Tensor) -> torch.Tensor:
        if complex_spec.ndim != 4 or complex_spec.size(-1) != 2:
            raise ValueError("complex_spec must have shape [batch, freq, time, 2]")

        summaries = []
        for band_slice in self.subbands:
            band = complex_spec[:, band_slice, :, :]
            summaries.append(band.mean(dim=1).transpose(1, 2))
        band_features = torch.cat(summaries, dim=1)
        hidden = self.tcn(self.band_encoder(band_features))
        gate = self.band_gate(hidden).mean(dim=1, keepdim=True)
        return self.out(hidden) * (1.0 + gate)


class SpeechPreservingHarmonicBranch(nn.Module):
    """Harmonic side branch that marks regions where speech harmonics should be kept."""

    def __init__(
        self,
        n_freqs: int,
        channels: int,
        preserve_bias: float = -2.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.magnitude_proj = nn.Sequential(
            nn.Conv1d(n_freqs, channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
        )
        self.feature_net = nn.Sequential(
            nn.Conv1d(2 * channels, channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
        )
        self.gate_head = nn.Conv1d(channels, n_freqs, kernel_size=1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, preserve_bias)

    def forward(self, explicit_features: torch.Tensor, complex_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        magnitude = complex_spec.pow(2).sum(dim=-1).clamp_min(self.eps).sqrt()
        magnitude_features = self.magnitude_proj(torch.log1p(magnitude))
        preserve_features = self.feature_net(torch.cat([explicit_features, magnitude_features], dim=1))
        preserve_gate = torch.sigmoid(self.gate_head(preserve_features)).unsqueeze(-1)
        return preserve_features, preserve_gate


class DualPathSeparator(nn.Module):
    """Explicit/implicit dual-path separator with complex mask prediction."""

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
        self.explicit = HarmonicPitchEncoder(
            sample_rate=sample_rate,
            n_fft=n_fft,
            out_channels=channels,
        )
        self.implicit = ImplicitMusicEncoder(
            n_freqs=self.n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
            out_channels=channels,
        )
        self.gate = nn.Sequential(nn.Conv1d(2 * channels, channels, kernel_size=1), nn.Sigmoid())
        self.mask_head = nn.Conv1d(2 * channels, 2 * self.n_freqs, kernel_size=1)
        self._init_identity_mask()

    def _init_identity_mask(self) -> None:
        """Start from the no-op complex mask `(1 + 0j)` for stable training."""

        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)
        with torch.no_grad():
            self.mask_head.bias[0::2].fill_(1.0)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        explicit_features = self.explicit(complex_spec)
        implicit_features = self.implicit(complex_spec)
        concat = torch.cat([explicit_features, implicit_features], dim=1)
        gate = self.gate(concat)
        weighted_explicit = gate * explicit_features
        weighted_implicit = (1.0 - gate) * implicit_features
        fusion_features = torch.cat([weighted_explicit, weighted_implicit], dim=1)
        mask = self.mask_head(fusion_features)
        mask = mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        mask = mask.transpose(1, 2)
        separated = apply_complex_mask(complex_spec, mask)
        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=fusion_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
        )


class DualPathTCNSeparator(DualPathSeparator):
    """Dual-path separator whose implicit path borrows Conv-TasNet TCN blocks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
        self.implicit = ConvTasNetStyleImplicitMusicEncoder(
            n_freqs=self.n_freqs,
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_subbands=num_subbands,
            hidden_channels=max(channels, 128),
            out_channels=channels,
            bottleneck_channels=channels,
            repeats=3,
            blocks_per_repeat=6,
        )


class DualPathTCNResidualHarmonicSeparator(DualPathTCNSeparator):
    """TCN implicit path plus speech-preserving harmonic branch and residual gate."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
        self.speech_preserve = SpeechPreservingHarmonicBranch(n_freqs=self.n_freqs, channels=channels)
        self.residual_gate_head = nn.Conv1d(3 * channels, self.n_freqs, kernel_size=1)
        nn.init.zeros_(self.residual_gate_head.weight)
        nn.init.constant_(self.residual_gate_head.bias, 2.0)

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        explicit_features = self.explicit(complex_spec)
        implicit_features = self.implicit(complex_spec)
        concat = torch.cat([explicit_features, implicit_features], dim=1)
        gate = self.gate(concat)
        weighted_explicit = gate * explicit_features
        weighted_implicit = (1.0 - gate) * implicit_features
        fusion_features = torch.cat([weighted_explicit, weighted_implicit], dim=1)

        raw_mask = self.mask_head(fusion_features)
        raw_mask = raw_mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        raw_mask = raw_mask.transpose(1, 2)

        preserve_features, speech_preserve_gate = self.speech_preserve(explicit_features, complex_spec)
        identity_mask = torch.zeros_like(raw_mask)
        identity_mask[..., 0] = 1.0
        mask = speech_preserve_gate * identity_mask + (1.0 - speech_preserve_gate) * raw_mask
        enhanced = apply_complex_mask(complex_spec, mask)

        residual_context = torch.cat([fusion_features, preserve_features], dim=1)
        residual_gate = torch.sigmoid(self.residual_gate_head(residual_context)).unsqueeze(-1)
        separated = residual_gate * enhanced + (1.0 - residual_gate) * complex_spec

        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=fusion_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
            enhanced_spec=enhanced,
            residual_gate=residual_gate,
            speech_preserve_gate=speech_preserve_gate,
            raw_mask=raw_mask,
        )


class DualPathTCNNoiseConditionedResidualHarmonicSeparator(DualPathTCNResidualHarmonicSeparator):
    """Residual-harmonic separator with an explicit noise/SNR-conditioned gate offset."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 256,
        num_subbands: int = 24,
    ) -> None:
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
        self.noise_condition = nn.Sequential(
            nn.Conv1d(4, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.ReLU(),
        )
        self.noise_gate_offset = nn.Conv1d(channels, self.n_freqs, kernel_size=1)
        nn.init.zeros_(self.noise_gate_offset.weight)
        nn.init.zeros_(self.noise_gate_offset.bias)

    def noise_condition_features(self, complex_spec: torch.Tensor) -> torch.Tensor:
        magnitude = torch.sqrt(complex_spec.pow(2).sum(dim=-1).clamp_min(1e-8))
        log_magnitude = torch.log1p(magnitude)
        total_energy = log_magnitude.mean(dim=1, keepdim=True)
        split_low = max(1, self.n_freqs // 4)
        split_high = max(split_low + 1, (3 * self.n_freqs) // 4)
        low_energy = log_magnitude[:, :split_low, :].mean(dim=1, keepdim=True)
        high_energy = log_magnitude[:, split_high:, :].mean(dim=1, keepdim=True)
        eps = 1e-6
        flatness = torch.exp(torch.log(magnitude + eps).mean(dim=1, keepdim=True)) / (
            magnitude.mean(dim=1, keepdim=True) + eps
        )
        return torch.cat(
            [
                total_energy,
                low_energy - total_energy,
                high_energy - total_energy,
                flatness.clamp(max=10.0),
            ],
            dim=1,
        )

    def forward(self, complex_spec: torch.Tensor) -> SeparatorOutput:
        explicit_features = self.explicit(complex_spec)
        implicit_features = self.implicit(complex_spec)
        concat = torch.cat([explicit_features, implicit_features], dim=1)
        gate = self.gate(concat)
        weighted_explicit = gate * explicit_features
        weighted_implicit = (1.0 - gate) * implicit_features
        fusion_features = torch.cat([weighted_explicit, weighted_implicit], dim=1)

        raw_mask = self.mask_head(fusion_features)
        raw_mask = raw_mask.transpose(1, 2).reshape(complex_spec.size(0), complex_spec.size(2), self.n_freqs, 2)
        raw_mask = raw_mask.transpose(1, 2)

        preserve_features, speech_preserve_gate = self.speech_preserve(explicit_features, complex_spec)
        identity_mask = torch.zeros_like(raw_mask)
        identity_mask[..., 0] = 1.0
        mask = speech_preserve_gate * identity_mask + (1.0 - speech_preserve_gate) * raw_mask
        enhanced = apply_complex_mask(complex_spec, mask)

        residual_context = torch.cat([fusion_features, preserve_features], dim=1)
        noise_features = self.noise_condition(self.noise_condition_features(complex_spec))
        residual_logits = self.residual_gate_head(residual_context) + self.noise_gate_offset(noise_features)
        residual_gate = torch.sigmoid(residual_logits).unsqueeze(-1)
        separated = residual_gate * enhanced + (1.0 - residual_gate) * complex_spec

        return SeparatorOutput(
            separated_spec=separated,
            mask=mask,
            fusion_features=fusion_features,
            gate=gate,
            explicit_features=explicit_features,
            implicit_features=implicit_features,
            enhanced_spec=enhanced,
            residual_gate=residual_gate,
            speech_preserve_gate=speech_preserve_gate,
            raw_mask=raw_mask,
        )
