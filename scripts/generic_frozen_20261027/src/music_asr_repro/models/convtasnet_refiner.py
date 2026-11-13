from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchaudio.models import conv_tasnet_base

from .dual_path_separator import apply_complex_mask
from .harmonic import HarmonicPitchEncoder


@dataclass(frozen=True)
class RefinerOutput:
    enhanced_waveform: torch.Tensor
    convtasnet_waveform: torch.Tensor
    refined_spec: torch.Tensor
    mask: torch.Tensor
    gate: torch.Tensor


class HarmonicAsrRefiner(nn.Module):
    """Harmonic-aware post-filter on top of a frozen Conv-TasNet frontend."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        channels: int = 64,
        hidden_channels: int = 128,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.channels = channels
        self.n_freqs = n_fft // 2 + 1
        self.residual_scale = residual_scale
        self.harmonic = HarmonicPitchEncoder(
            sample_rate=sample_rate,
            n_fft=n_fft,
            out_channels=channels,
        )
        # Per-frame summary of mixture, Conv-TasNet estimate, and residual spectra.
        self.spec_encoder = nn.Sequential(
            nn.Conv1d(6, hidden_channels, kernel_size=5, padding=2),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels),
            nn.SiLU(),
            nn.Conv1d(hidden_channels, channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(2 * channels, channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.SiLU(),
        )
        self.gate_head = nn.Sequential(nn.Conv1d(channels, 1, kernel_size=1), nn.Sigmoid())
        self.mask_head = nn.Conv1d(channels, 2 * self.n_freqs, kernel_size=1)
        self._init_residual_identity()

    def _init_residual_identity(self) -> None:
        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)

    def forward(self, mixture_spec: torch.Tensor, convtasnet_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mixture_spec.shape != convtasnet_spec.shape:
            raise ValueError("mixture_spec and convtasnet_spec must have the same shape")
        residual_spec = mixture_spec - convtasnet_spec
        merged = torch.cat([mixture_spec, convtasnet_spec, residual_spec], dim=-1)
        frame_features = merged.mean(dim=1).transpose(1, 2)
        spec_features = self.spec_encoder(frame_features)
        harmonic_features = self.harmonic(mixture_spec)
        hidden = self.fusion(torch.cat([spec_features, harmonic_features], dim=1))
        gate = self.gate_head(hidden)
        residual_mask = self.mask_head(hidden).transpose(1, 2).reshape(
            mixture_spec.size(0),
            mixture_spec.size(2),
            self.n_freqs,
            2,
        )
        residual_mask = residual_mask.transpose(1, 2)
        # Bounded residual mask keeps the Conv-TasNet output close to identity at init.
        mask = residual_mask.tanh()
        refined_delta = apply_complex_mask(convtasnet_spec, mask)
        refined = convtasnet_spec + self.residual_scale * gate.transpose(1, 2).unsqueeze(1) * refined_delta
        return refined, mask, gate


class ConvTasNetHarmonicRefiner(nn.Module):
    """Frozen Conv-TasNet plus trainable harmonic-aware residual refiner."""

    def __init__(
        self,
        convtasnet_checkpoint: str,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        channels: int = 64,
        freeze_convtasnet: bool = True,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.channels = channels
        self.residual_scale = residual_scale
        self.convtasnet = conv_tasnet_base(num_sources=2)
        checkpoint = torch.load(convtasnet_checkpoint, map_location="cpu")
        self.convtasnet.load_state_dict(checkpoint["model"])
        self.freeze_convtasnet = freeze_convtasnet
        if freeze_convtasnet:
            self.convtasnet.eval()
            for param in self.convtasnet.parameters():
                param.requires_grad_(False)
        self.refiner = HarmonicAsrRefiner(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            residual_scale=residual_scale,
        )

    def train(self, mode: bool = True) -> "ConvTasNetHarmonicRefiner":
        super().train(mode)
        if self.freeze_convtasnet:
            self.convtasnet.eval()
        return self

    def forward(self, mixture_waveform: torch.Tensor) -> RefinerOutput:
        from music_asr_repro.data.audio import complex_istft, complex_stft

        if mixture_waveform.ndim != 2:
            raise ValueError("mixture_waveform must have shape [batch, time]")
        with torch.no_grad() if self.freeze_convtasnet else torch.enable_grad():
            separated = self.convtasnet(mixture_waveform.unsqueeze(1))
            convtasnet_waveform = separated[:, 0, :]
        mixture_specs = []
        convtasnet_specs = []
        for mixture, enhanced in zip(mixture_waveform, convtasnet_waveform, strict=True):
            mixture_specs.append(complex_stft(mixture, n_fft=self.n_fft, hop_length=self.hop_length))
            convtasnet_specs.append(complex_stft(enhanced, n_fft=self.n_fft, hop_length=self.hop_length))
        mixture_spec = torch.stack(mixture_specs, dim=0)
        convtasnet_spec = torch.stack(convtasnet_specs, dim=0)
        refined_spec, mask, gate = self.refiner(mixture_spec, convtasnet_spec)
        enhanced = torch.stack(
            [
                complex_istft(spec, length=mixture_waveform.size(1), n_fft=self.n_fft, hop_length=self.hop_length)
                for spec in refined_spec
            ],
            dim=0,
        )
        return RefinerOutput(
            enhanced_waveform=enhanced,
            convtasnet_waveform=convtasnet_waveform,
            refined_spec=refined_spec,
            mask=mask,
            gate=gate,
        )
