from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torchaudio
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm, trange

from music_asr_repro.data.audio import complex_istft, complex_stft, crop_or_pad, load_audio_mono
from music_asr_repro.data.manifest import read_jsonl
from music_asr_repro.data.mixing import mix_at_snr
from music_asr_repro.models.losses import multi_resolution_stft_loss, si_snr, si_snr_loss, spectral_consistency_loss


@dataclass
class UnitOutput:
    separated_spec: torch.Tensor


def apply_complex_mask(complex_spec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    real = complex_spec[..., 0] * mask[..., 0] - complex_spec[..., 1] * mask[..., 1]
    imag = complex_spec[..., 0] * mask[..., 1] + complex_spec[..., 1] * mask[..., 0]
    return torch.stack([real, imag], dim=-1)


def init_identity_mask_2d(head: nn.Conv2d) -> None:
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    with torch.no_grad():
        head.bias[0].fill_(1.0)


class Residual2dBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=pad),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size, padding=pad),
            nn.GroupNorm(4, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class GridBlock(nn.Module):
    """TF-GridNet-style light block: alternating temporal and spectral grid passes."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.frequency = nn.Sequential(
            nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.mix = Residual2dBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.temporal(x)
        x = x + self.frequency(x)
        return self.mix(x)


class TFGridLite(nn.Module):
    def __init__(self, channels: int = 24, blocks: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2, channels, 1), nn.GroupNorm(4, channels), nn.SiLU())
        self.blocks = nn.Sequential(*[GridBlock(channels) for _ in range(blocks)])
        self.mask_head = nn.Conv2d(channels, 2, 1)
        init_identity_mask_2d(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> UnitOutput:
        x = complex_spec.permute(0, 3, 1, 2)
        hidden = self.blocks(self.encoder(x))
        mask = self.mask_head(hidden).permute(0, 2, 3, 1)
        return UnitOutput(separated_spec=apply_complex_mask(complex_spec, mask))


class PhaseLite(nn.Module):
    """MP-SENet-style light magnitude/phase enhancement baseline."""

    def __init__(self, channels: int = 32, blocks: int = 6) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1), nn.GroupNorm(4, channels), nn.SiLU())
        self.blocks = nn.Sequential(*[Residual2dBlock(channels) for _ in range(blocks)])
        self.mag_head = nn.Conv2d(channels, 1, 1)
        self.phase_head = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.mag_head.weight)
        nn.init.zeros_(self.mag_head.bias)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)

    def forward(self, complex_spec: torch.Tensor) -> UnitOutput:
        real = complex_spec[..., 0]
        imag = complex_spec[..., 1]
        mag = torch.sqrt(real.square() + imag.square()).clamp_min(1e-8)
        log_mag = torch.log1p(mag)
        cos = real / mag
        sin = imag / mag
        phase = torch.atan2(imag, real)
        x = torch.stack([log_mag, mag / (mag.mean(dim=(1, 2), keepdim=True) + 1e-8), cos, sin], dim=1)
        hidden = self.blocks(self.in_proj(x))
        mag_scale = 2.0 * torch.sigmoid(self.mag_head(hidden)).squeeze(1)
        phase_delta = 0.5 * math.pi * torch.tanh(self.phase_head(hidden)).squeeze(1)
        enhanced_mag = mag * mag_scale
        enhanced_phase = phase + phase_delta
        return UnitOutput(separated_spec=torch.stack([enhanced_mag * enhanced_phase.cos(), enhanced_mag * enhanced_phase.sin()], dim=-1))


class LearnableSigmoid2d(nn.Module):
    def __init__(self, freq_bins: int, beta: float = 2.0) -> None:
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(freq_bins, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.beta * torch.sigmoid(self.slope.to(dtype=x.dtype, device=x.device) * x)


class MPDenseBlock(nn.Module):
    def __init__(self, channels: int, depth: int = 4, kernel_size: tuple[int, int] = (2, 3)) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for idx in range(depth):
            dilation = 2**idx
            self.layers.append(
                nn.Sequential(
                    nn.ConstantPad2d((1, 1, dilation, 0), value=0.0),
                    nn.Conv2d(channels * (idx + 1), channels, kernel_size, dilation=(dilation, 1)),
                    nn.InstanceNorm2d(channels, affine=True),
                    nn.PReLU(channels),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        for layer in self.layers:
            out = layer(skip)
            skip = torch.cat([out, skip], dim=1)
        return out


class MPSubPixelConvTranspose2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], upscale: int = 2) -> None:
        super().__init__()
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)
        self.conv = nn.Conv2d(in_channels, out_channels * upscale, kernel_size=kernel_size, stride=(1, 1))
        self.upscale = upscale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(self.pad(x))
        bsz, channels, time, freq = out.shape
        out = out.view(bsz, self.upscale, channels // self.upscale, time, freq)
        out = out.permute(0, 2, 3, 4, 1).contiguous()
        return out.view(bsz, channels // self.upscale, time, freq * self.upscale)


class MPDenseEncoder(nn.Module):
    def __init__(self, channels: int, in_channels: int = 2) -> None:
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_channels, channels, 1),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )
        self.dense = MPDenseBlock(channels)
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 3), stride=(1, 2), padding=(0, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.dense(self.in_conv(x)))


class MPFeedForward(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, channels * 2, num_layers=1, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(channels * 4, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class MPTransformerBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = MPFeedForward(channels, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = self.norm1(x)
        xt, _ = self.attn(xt, xt, xt, need_weights=False)
        x = x + self.drop1(xt)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class MPTimeFrequencyBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4) -> None:
        super().__init__()
        self.time_transformer = MPTransformerBlock(channels, heads=heads)
        self.freq_transformer = MPTransformerBlock(channels, heads=heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, channels, time, freq = x.shape
        seq = x.permute(0, 3, 2, 1).contiguous().view(bsz * freq, time, channels)
        seq = self.time_transformer(seq) + seq
        seq = seq.view(bsz, freq, time, channels).permute(0, 2, 1, 3).contiguous().view(bsz * time, freq, channels)
        seq = self.freq_transformer(seq) + seq
        return seq.view(bsz, time, freq, channels).permute(0, 3, 1, 2).contiguous()


class MPMaskDecoder(nn.Module):
    def __init__(self, channels: int, freq_bins: int) -> None:
        super().__init__()
        self.dense = MPDenseBlock(channels)
        self.mask_conv = nn.Sequential(
            MPSubPixelConvTranspose2d(channels, channels, (1, 3), upscale=2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
            nn.Conv2d(channels, 1, (1, 2)),
        )
        self.lsigmoid = LearnableSigmoid2d(freq_bins=freq_bins, beta=2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mask_conv(self.dense(x))
        x = x.permute(0, 3, 2, 1).squeeze(-1)
        return self.lsigmoid(x)


class MPPhaseDecoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dense = MPDenseBlock(channels)
        self.phase_conv = nn.Sequential(
            MPSubPixelConvTranspose2d(channels, channels, (1, 3), upscale=2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
        )
        self.real = nn.Conv2d(channels, 1, (1, 2))
        self.imag = nn.Conv2d(channels, 1, (1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.phase_conv(self.dense(x))
        phase = torch.atan2(self.imag(x), self.real(x))
        return phase.permute(0, 3, 2, 1).squeeze(-1)


class MPFullPhase(nn.Module):
    """MP-SENet-style full magnitude/phase encoder-decoder backbone."""

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        *,
        sample_rate: int = 16000,
        n_fft: int = 400,
        compress_factor: float = 1.0,
        use_harmonic: bool = False,
        use_preserve: bool = False,
        use_residual: bool = False,
        circular_preserve: bool = False,
    ) -> None:
        super().__init__()
        if compress_factor <= 0:
            raise ValueError("compress_factor must be positive")
        self.compress_factor = float(compress_factor)
        self.use_harmonic = use_harmonic
        self.use_preserve = use_preserve
        self.use_residual = use_residual
        self.circular_preserve = circular_preserve
        self.freq_bins = n_fft // 2 + 1
        self.encoder = MPDenseEncoder(channels, in_channels=2)
        self.tf_blocks = nn.ModuleList([MPTimeFrequencyBlock(channels) for _ in range(blocks)])
        self.mask_decoder = MPMaskDecoder(channels, freq_bins=self.freq_bins)
        self.phase_decoder = MPPhaseDecoder(channels)
        if use_harmonic or use_preserve or use_residual:
            self.register_buffer("pitch_mask", pitch_harmonic_mask(sample_rate=sample_rate, n_fft=n_fft), persistent=False)
        if use_harmonic:
            self.pitch_proj = nn.Sequential(nn.Conv1d(self.pitch_mask.size(0), channels, 1), nn.GroupNorm(4, channels), nn.SiLU())
            self.harmonic_gain = nn.Conv2d(channels + 1, channels, 1)
            self.harmonic_bias = nn.Conv2d(channels + 1, channels, 1)
            nn.init.zeros_(self.harmonic_gain.weight)
            nn.init.zeros_(self.harmonic_gain.bias)
            nn.init.zeros_(self.harmonic_bias.weight)
            nn.init.zeros_(self.harmonic_bias.bias)
        if use_preserve:
            self.preserve_head = nn.Sequential(
                nn.Conv2d(channels + 1, channels, 3, padding=1),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv2d(channels, 1, 1),
            )
            nn.init.zeros_(self.preserve_head[-1].weight)
            nn.init.constant_(self.preserve_head[-1].bias, -2.0)
        if use_residual:
            self.residual_head = nn.Sequential(
                nn.Conv2d(channels + 5, channels, 3, padding=1),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv2d(channels, 1, 1),
            )
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.constant_(self.residual_head[-1].bias, 2.0)

    def harmonic_features(self, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self.pitch_mask.to(device=mag.device, dtype=mag.dtype)
        power = mag.square()
        pitch_norm = mask.sum(dim=-1).clamp_min(1.0).view(1, -1, 1)
        pitch_energy = torch.einsum("pf,bft->bpt", mask, power) / pitch_norm
        pitch_energy = torch.log1p(pitch_energy)
        freq_norm = mask.sum(dim=0).clamp_min(1.0).view(1, -1, 1)
        harmonic_map = torch.einsum("bpt,pf->bft", pitch_energy, mask) / freq_norm
        harmonic_map = harmonic_map / (harmonic_map.mean(dim=(1, 2), keepdim=True) + 1e-8)
        return pitch_energy, torch.log1p(harmonic_map).unsqueeze(1)

    def noise_features(self, mag: torch.Tensor, log_mag: torch.Tensor) -> torch.Tensor:
        total = log_mag.mean(dim=1, keepdim=True)
        split_low = max(1, mag.size(1) // 4)
        split_high = max(split_low + 1, (3 * mag.size(1)) // 4)
        low = log_mag[:, :split_low, :].mean(dim=1, keepdim=True) - total
        high = log_mag[:, split_high:, :].mean(dim=1, keepdim=True) - total
        flatness = torch.exp(torch.log(mag + 1e-8).mean(dim=1, keepdim=True)) / (mag.mean(dim=1, keepdim=True) + 1e-8)
        noise = torch.stack([total, low, high, flatness.clamp(max=10.0)], dim=1).squeeze(2)
        return noise.unsqueeze(2).expand(-1, -1, mag.size(1), -1)

    def forward(self, complex_spec: torch.Tensor) -> UnitOutput:
        real = complex_spec[..., 0]
        imag = complex_spec[..., 1]
        mag = torch.sqrt(real.square() + imag.square()).clamp_min(1e-8)
        phase = torch.atan2(imag, real)
        model_mag = mag.pow(self.compress_factor)
        x = torch.stack([model_mag, phase], dim=1).permute(0, 1, 3, 2)
        hidden = self.encoder(x)
        for block in self.tf_blocks:
            hidden = block(hidden)

        harmonic_map = None
        if self.use_harmonic:
            pitch_energy, harmonic_map = self.harmonic_features(mag)
            _, _, time_half, freq_half = hidden.shape
            pitch_context = self.pitch_proj(pitch_energy).unsqueeze(-1).expand(-1, -1, -1, freq_half)
            harmonic_half = F.interpolate(harmonic_map.permute(0, 1, 3, 2), size=(time_half, freq_half), mode="bilinear", align_corners=False)
            harmonic_context = torch.cat([pitch_context, harmonic_half], dim=1)
            hidden = hidden * (1.0 + torch.tanh(self.harmonic_gain(harmonic_context))) + self.harmonic_bias(harmonic_context)

        mag_mask = self.mask_decoder(hidden)
        enhanced_model_mag = model_mag * mag_mask
        enhanced_mag = enhanced_model_mag.clamp_min(1e-12).pow(1.0 / self.compress_factor)
        enhanced_phase = self.phase_decoder(hidden)

        if self.use_preserve:
            hidden_full = F.interpolate(hidden, size=(phase.size(2), phase.size(1)), mode="bilinear", align_corners=False)
            if harmonic_map is None:
                _, harmonic_map = self.harmonic_features(mag)
            full_context = torch.cat([hidden_full, harmonic_map.permute(0, 1, 3, 2)], dim=1)
            preserve_gate = torch.sigmoid(self.preserve_head(full_context)).squeeze(1).permute(0, 2, 1)
            enhanced_mag = preserve_gate * mag + (1.0 - preserve_gate) * enhanced_mag
            if self.circular_preserve:
                phase_delta = torch.atan2(torch.sin(enhanced_phase - phase), torch.cos(enhanced_phase - phase))
                enhanced_phase = phase + (1.0 - preserve_gate) * phase_delta
            else:
                enhanced_phase = preserve_gate * phase + (1.0 - preserve_gate) * enhanced_phase

        enhanced = torch.stack([enhanced_mag * enhanced_phase.cos(), enhanced_mag * enhanced_phase.sin()], dim=-1)
        if self.use_residual:
            hidden_full = F.interpolate(hidden, size=(phase.size(2), phase.size(1)), mode="bilinear", align_corners=False)
            if harmonic_map is None:
                _, harmonic_map = self.harmonic_features(mag)
            residual_in = torch.cat(
                [hidden_full, harmonic_map.permute(0, 1, 3, 2), self.noise_features(mag, torch.log1p(mag)).permute(0, 1, 3, 2)],
                dim=1,
            )
            residual_gate = torch.sigmoid(self.residual_head(residual_in)).squeeze(1).permute(0, 2, 1).unsqueeze(-1)
            enhanced = residual_gate * enhanced + (1.0 - residual_gate) * complex_spec
        return UnitOutput(separated_spec=enhanced)


def pitch_harmonic_mask(
    sample_rate: int = 16000,
    n_fft: int = 1024,
    num_pitches: int = 88,
    num_harmonics: int = 6,
    half_width_octave: float = 1.0 / 24.0,
) -> torch.Tensor:
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    pitch_ids = torch.arange(1, num_pitches + 1, dtype=torch.float32)
    pitch_freqs = 440.0 * torch.pow(torch.tensor(2.0), (pitch_ids - 49.0) / 12.0)
    masks = []
    for pitch_hz in pitch_freqs:
        pitch_mask = torch.zeros_like(freqs)
        for harmonic_idx in range(1, num_harmonics + 1):
            center = pitch_hz * harmonic_idx
            low = center * (2.0 ** (-half_width_octave))
            high = center * (2.0 ** half_width_octave)
            pitch_mask = torch.maximum(pitch_mask, ((freqs >= low) & (freqs <= high)).to(freqs.dtype))
        masks.append(pitch_mask)
    return torch.stack(masks, dim=0)


def linear_band_mask(n_fft: int = 1024, num_bands: int = 88) -> torch.Tensor:
    """Parameter-free non-harmonic control with the same context dimensions."""

    freq_bins = n_fft // 2 + 1
    edges = torch.linspace(0, freq_bins, num_bands + 1).round().to(torch.long)
    masks = torch.zeros(num_bands, freq_bins)
    for band_idx in range(num_bands):
        start = int(edges[band_idx])
        end = max(start + 1, int(edges[band_idx + 1]))
        masks[band_idx, start:min(end, freq_bins)] = 1.0
    return masks


def context_frequency_mask(
    mode: str,
    *,
    sample_rate: int,
    n_fft: int,
    num_pitches: int = 88,
) -> torch.Tensor:
    harmonic = pitch_harmonic_mask(sample_rate=sample_rate, n_fft=n_fft, num_pitches=num_pitches)
    if mode == "harmonic":
        return harmonic
    if mode == "linear_band":
        return linear_band_mask(n_fft=n_fft, num_bands=num_pitches)
    if mode == "shuffled_harmonic":
        generator = torch.Generator().manual_seed(3407)
        permutation = torch.randperm(harmonic.size(1), generator=generator)
        return harmonic[:, permutation]
    raise ValueError(f"unknown context mode: {mode}")


class HarmonicPhaseLite(nn.Module):
    """Phase-aware backbone conditioned by music/speech harmonic structure."""

    def __init__(
        self,
        channels: int = 32,
        blocks: int = 6,
        *,
        use_preserve: bool = False,
        use_residual: bool = False,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        context_mode: str = "harmonic",
    ) -> None:
        super().__init__()
        self.use_preserve = use_preserve
        self.use_residual = use_residual
        self.context_mode = context_mode
        self.register_buffer(
            "pitch_mask",
            context_frequency_mask(context_mode, sample_rate=sample_rate, n_fft=n_fft),
            persistent=False,
        )
        self.in_proj = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1), nn.GroupNorm(4, channels), nn.SiLU())
        self.blocks = nn.Sequential(*[Residual2dBlock(channels) for _ in range(blocks)])
        self.pitch_proj = nn.Sequential(nn.Conv1d(self.pitch_mask.size(0), channels, 1), nn.GroupNorm(4, channels), nn.SiLU())
        self.harmonic_gain = nn.Conv2d(channels + 1, channels, 1)
        self.harmonic_bias = nn.Conv2d(channels + 1, channels, 1)
        self.mag_head = nn.Conv2d(channels, 1, 1)
        self.phase_head = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.harmonic_gain.weight)
        nn.init.zeros_(self.harmonic_gain.bias)
        nn.init.zeros_(self.harmonic_bias.weight)
        nn.init.zeros_(self.harmonic_bias.bias)
        nn.init.zeros_(self.mag_head.weight)
        nn.init.zeros_(self.mag_head.bias)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)
        if use_preserve:
            self.preserve_head = nn.Sequential(
                nn.Conv2d(channels + 1, channels, 3, padding=1),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv2d(channels, 1, 1),
            )
            nn.init.zeros_(self.preserve_head[-1].weight)
            nn.init.constant_(self.preserve_head[-1].bias, -2.0)
        if use_residual:
            self.residual_head = nn.Sequential(
                nn.Conv2d(channels + 5, channels, 3, padding=1),
                nn.GroupNorm(4, channels),
                nn.SiLU(),
                nn.Conv2d(channels, 1, 1),
            )
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.constant_(self.residual_head[-1].bias, 2.0)

    def harmonic_features(self, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self.pitch_mask.to(device=mag.device, dtype=mag.dtype)
        power = mag.square()
        pitch_norm = mask.sum(dim=-1).clamp_min(1.0).view(1, -1, 1)
        pitch_energy = torch.einsum("pf,bft->bpt", mask, power) / pitch_norm
        pitch_energy = torch.log1p(pitch_energy)
        freq_norm = mask.sum(dim=0).clamp_min(1.0).view(1, -1, 1)
        harmonic_map = torch.einsum("bpt,pf->bft", pitch_energy, mask) / freq_norm
        harmonic_map = harmonic_map / (harmonic_map.mean(dim=(1, 2), keepdim=True) + 1e-8)
        return pitch_energy, torch.log1p(harmonic_map).unsqueeze(1)

    def noise_features(self, mag: torch.Tensor, log_mag: torch.Tensor) -> torch.Tensor:
        total = log_mag.mean(dim=1, keepdim=True)
        split_low = max(1, mag.size(1) // 4)
        split_high = max(split_low + 1, (3 * mag.size(1)) // 4)
        low = log_mag[:, :split_low, :].mean(dim=1, keepdim=True) - total
        high = log_mag[:, split_high:, :].mean(dim=1, keepdim=True) - total
        flatness = torch.exp(torch.log(mag + 1e-8).mean(dim=1, keepdim=True)) / (mag.mean(dim=1, keepdim=True) + 1e-8)
        noise = torch.stack([total, low, high, flatness.clamp(max=10.0)], dim=1).squeeze(2)
        return noise.unsqueeze(2).expand(-1, -1, mag.size(1), -1)

    def forward(self, complex_spec: torch.Tensor) -> UnitOutput:
        real = complex_spec[..., 0]
        imag = complex_spec[..., 1]
        mag = torch.sqrt(real.square() + imag.square()).clamp_min(1e-8)
        log_mag = torch.log1p(mag)
        cos = real / mag
        sin = imag / mag
        phase = torch.atan2(imag, real)

        x = torch.stack([log_mag, mag / (mag.mean(dim=(1, 2), keepdim=True) + 1e-8), cos, sin], dim=1)
        hidden = self.blocks(self.in_proj(x))
        pitch_energy, harmonic_map = self.harmonic_features(mag)
        pitch_context = self.pitch_proj(pitch_energy).unsqueeze(2).expand(-1, -1, mag.size(1), -1)
        harmonic_context = torch.cat([pitch_context, harmonic_map], dim=1)
        hidden = hidden * (1.0 + torch.tanh(self.harmonic_gain(harmonic_context))) + self.harmonic_bias(harmonic_context)

        mag_scale = 2.0 * torch.sigmoid(self.mag_head(hidden)).squeeze(1)
        phase_delta = 0.5 * math.pi * torch.tanh(self.phase_head(hidden)).squeeze(1)
        if self.use_preserve:
            preserve_gate = torch.sigmoid(self.preserve_head(torch.cat([hidden, harmonic_map], dim=1))).squeeze(1)
            mag_scale = preserve_gate + (1.0 - preserve_gate) * mag_scale
            phase_delta = (1.0 - preserve_gate) * phase_delta

        enhanced_mag = mag * mag_scale
        enhanced_phase = phase + phase_delta
        enhanced = torch.stack([enhanced_mag * enhanced_phase.cos(), enhanced_mag * enhanced_phase.sin()], dim=-1)
        if self.use_residual:
            residual_in = torch.cat([hidden, harmonic_map, self.noise_features(mag, log_mag)], dim=1)
            residual_gate = torch.sigmoid(self.residual_head(residual_in)).squeeze(1).unsqueeze(-1)
            enhanced = residual_gate * enhanced + (1.0 - residual_gate) * complex_spec
        return UnitOutput(separated_spec=enhanced)


class GatedSeqBlock(nn.Module):
    """Mamba/SPMamba-inspired light gated sequence block without external mamba_ssm."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        pad = dilation
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=pad, dilation=dilation, groups=channels)
        self.mix = nn.Conv1d(channels, 2 * channels, 1)
        self.norm = nn.GroupNorm(4, channels)
        self.freq = nn.Sequential(
            nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, channels, freqs, frames = x.shape
        seq = x.mean(dim=2)
        seq = self.norm(self.depthwise(seq))
        value, gate = self.mix(seq).chunk(2, dim=1)
        seq_out = value * torch.sigmoid(gate)
        x = x + seq_out.unsqueeze(2)
        return x + self.freq(x)


class SeqLite(nn.Module):
    def __init__(self, channels: int = 32, blocks: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2, channels, 1), nn.GroupNorm(4, channels), nn.SiLU())
        self.blocks = nn.Sequential(*[GatedSeqBlock(channels, 2 ** (idx % 4)) for idx in range(blocks)])
        self.mask_head = nn.Conv2d(channels, 2, 1)
        init_identity_mask_2d(self.mask_head)

    def forward(self, complex_spec: torch.Tensor) -> UnitOutput:
        hidden = self.blocks(self.encoder(complex_spec.permute(0, 3, 1, 2)))
        mask = self.mask_head(hidden).permute(0, 2, 3, 1)
        return UnitOutput(separated_spec=apply_complex_mask(complex_spec, mask))


def build_unit(arch: str, channels: int, blocks: int, *, sample_rate: int = 16000, n_fft: int = 1024) -> nn.Module:
    if arch == "tfgrid_lite":
        return TFGridLite(channels=channels, blocks=blocks)
    if arch == "phase_lite":
        return PhaseLite(channels=channels, blocks=blocks)
    if arch == "phase_harmonic_lite":
        return HarmonicPhaseLite(channels=channels, blocks=blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch == "phase_linear_context_lite":
        return HarmonicPhaseLite(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            context_mode="linear_band",
        )
    if arch == "phase_shuffled_context_lite":
        return HarmonicPhaseLite(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            context_mode="shuffled_harmonic",
        )
    if arch == "phase_harmonic_preserve_lite":
        return HarmonicPhaseLite(channels=channels, blocks=blocks, use_preserve=True, sample_rate=sample_rate, n_fft=n_fft)
    if arch == "phase_harmonic_full_lite":
        return HarmonicPhaseLite(channels=channels, blocks=blocks, use_preserve=True, use_residual=True, sample_rate=sample_rate, n_fft=n_fft)
    if arch == "mp_full":
        return MPFullPhase(channels=channels, blocks=blocks, sample_rate=sample_rate, n_fft=n_fft)
    if arch == "mp_reference_full":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            compress_factor=0.3,
        )
    if arch == "mp_reference_harmonic_preserve":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            compress_factor=0.3,
            use_harmonic=True,
            use_preserve=True,
        )
    if arch == "mp_reference_harmonic_preserve_circular":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            compress_factor=0.3,
            use_harmonic=True,
            use_preserve=True,
            circular_preserve=True,
        )
    if arch == "mp_reference_harmonic_only":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            compress_factor=0.3,
            use_harmonic=True,
        )
    if arch == "mp_reference_preserve_only":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            compress_factor=0.3,
            use_preserve=True,
            circular_preserve=True,
        )
    if arch == "mp_harmonic_only_full":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            use_harmonic=True,
        )
    if arch == "mp_harmonic_preserve_full":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            use_harmonic=True,
            use_preserve=True,
        )
    if arch == "mp_harmonic_full":
        return MPFullPhase(
            channels=channels,
            blocks=blocks,
            sample_rate=sample_rate,
            n_fft=n_fft,
            use_harmonic=True,
            use_preserve=True,
            use_residual=True,
        )
    if arch == "seq_lite":
        return SeqLite(channels=channels, blocks=blocks)
    raise ValueError(f"unknown arch: {arch}")


def normalize_text(text: str) -> str:
    text = text.upper()
    text = re.sub(r"[^A-Z ]+", " ", text)
    return " ".join(text.split())


def load_indexed_eval_items(manifest: str, keep_snrs: str, limit: int) -> list[tuple[int, dict]]:
    keep = (
        set()
        if keep_snrs.strip().lower() == "all"
        else {float(value) for value in keep_snrs.split(",") if value.strip()}
    )
    items = [
        (manifest_idx, item)
        for manifest_idx, item in enumerate(read_jsonl(manifest))
        if not keep or float(item["snr_db"]) in keep
    ]
    return items[:limit] if limit > 0 else items


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, start=1):
        cur = [i]
        for j, hyp_token in enumerate(hyp, start=1):
            cost = 0 if ref_token == hyp_token else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def word_error_count(ref_text: str, hyp_text: str) -> tuple[int, int]:
    ref_words = normalize_text(ref_text).split()
    hyp_words = normalize_text(hyp_text).split()
    return edit_distance(ref_words, hyp_words), len(ref_words)


def greedy_decode(emissions: torch.Tensor, labels: tuple[str, ...] | list[str]) -> str:
    token_ids = torch.argmax(emissions, dim=-1)
    token_ids = torch.unique_consecutive(token_ids, dim=-1)
    blank = labels.index("-") if "-" in labels else 0
    pieces = [labels[token_id] for token_id in token_ids.tolist() if token_id != blank]
    return "".join(pieces).replace("|", " ").strip()


def load_train_pair(item: dict, sample_rate: int, seconds: float, idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    num_samples = int(sample_rate * seconds)
    speech = crop_or_pad(load_audio_mono(item["speech_audio"], sample_rate=sample_rate), num_samples=num_samples, start=0)
    music = load_audio_mono(item["music_audio"], sample_rate=sample_rate)
    music_start = (idx * sample_rate) % max(1, music.numel())
    music = crop_or_pad(music, num_samples=num_samples, start=music_start)
    mixed = mix_at_snr(speech, music, snr_db=float(item["snr_db"])).mixture
    return mixed.to(device), speech.to(device)


def load_eval_pair(item: dict, sample_rate: int, idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    speech = load_audio_mono(item["speech_audio"], sample_rate=sample_rate)
    music = load_audio_mono(item["music_audio"], sample_rate=sample_rate)
    music_start = (idx * sample_rate) % max(1, music.numel())
    mixed = mix_at_snr(speech, music, snr_db=float(item["snr_db"]), start=music_start).mixture
    return mixed.to(device), speech.to(device)


def save_checkpoint(path: Path, model: nn.Module, args: argparse.Namespace, history: list[dict]) -> None:
    torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, path)


def load_partial_init(model: nn.Module, checkpoint_path: str, out_dir: Path) -> None:
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    incompatible = model.load_state_dict(state, strict=False)
    report = {
        "init_checkpoint": checkpoint_path,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
    (out_dir / "init_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    model = build_unit(args.arch, args.channels, args.blocks, sample_rate=args.sample_rate, n_fft=args.n_fft).to(device)
    load_partial_init(model, args.init_checkpoint, out_dir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history: list[dict] = []
    progress = (out_dir / "loss_history.jsonl").open("w", encoding="utf-8")
    for step in trange(args.steps, desc="generic-units-train"):
        optimizer.zero_grad(set_to_none=True)
        loss_sums = {"loss": 0.0, "spec_loss": 0.0, "si_snr_loss": 0.0, "mrstft_loss": 0.0}
        micro_batches = 0
        finite_losses = True
        for accum_idx in range(args.grad_accum_steps):
            micro_step = step * args.grad_accum_steps + accum_idx
            sample_base = micro_step * args.batch_size
            batch_items = [items[(sample_base + i) % len(items)] for i in range(args.batch_size)]
            mixtures, speeches = [], []
            for offset, item in enumerate(batch_items):
                mixture, speech = load_train_pair(item, args.sample_rate, args.seconds, sample_base + offset, device)
                mixtures.append(mixture)
                speeches.append(speech)
            mixture_wav = torch.stack(mixtures)
            speech_wav = torch.stack(speeches)
            mixture_spec = torch.stack([complex_stft(w, n_fft=args.n_fft, hop_length=args.hop_length) for w in mixture_wav])
            speech_spec = torch.stack([complex_stft(w, n_fft=args.n_fft, hop_length=args.hop_length) for w in speech_wav])
            out = model(mixture_spec)
            enhanced = torch.stack(
                [
                    complex_istft(spec, length=mixture_wav.size(-1), n_fft=args.n_fft, hop_length=args.hop_length)
                    for spec in out.separated_spec
                ]
            )
            spec_loss = spectral_consistency_loss(out.separated_spec, speech_spec)
            wav_loss = si_snr_loss(enhanced, speech_wav)
            mr_loss = multi_resolution_stft_loss(enhanced, speech_wav) if args.mrstft_weight > 0 else enhanced.new_zeros(())
            loss = args.spectral_weight * spec_loss + args.si_snr_weight * wav_loss + args.mrstft_weight * mr_loss
            micro_batches += 1
            for name, value in {
                "loss": loss,
                "spec_loss": spec_loss,
                "si_snr_loss": wav_loss,
                "mrstft_loss": mr_loss,
            }.items():
                loss_sums[name] += float(value.detach().cpu())
            if not bool(torch.isfinite(loss.detach())):
                finite_losses = False
                break
            (loss / args.grad_accum_steps).backward()

        if finite_losses:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=False)
        else:
            grad_norm = torch.tensor(float("nan"), device=device)
        update_applied = bool(finite_losses and torch.isfinite(grad_norm.detach()))
        if update_applied:
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
        row = {
            "step": step,
            "loss": loss_sums["loss"] / micro_batches,
            "spec_loss": loss_sums["spec_loss"] / micro_batches,
            "si_snr_loss": loss_sums["si_snr_loss"] / micro_batches,
            "mrstft_loss": loss_sums["mrstft_loss"] / micro_batches,
            "grad_norm": float(grad_norm.detach().cpu()),
            "update_applied": update_applied,
            "micro_batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_batch_size": args.batch_size * args.grad_accum_steps,
        }
        history.append(row)
        if args.log_every > 0 and (step == 0 or (step + 1) % args.log_every == 0):
            progress.write(json.dumps(row) + "\n")
            progress.flush()
        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            save_checkpoint(out_dir / f"checkpoint_step{step + 1}.pt", model, args, history)
    progress.close()
    (out_dir / "loss_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_checkpoint(out_dir / "model.pt", model, args, history)
    print(
        json.dumps(
            {
                "device": str(device),
                "arch": args.arch,
                "steps": args.steps,
                "effective_batch_size": args.batch_size * args.grad_accum_steps,
                "first": history[0],
                "last": history[-1],
            },
            indent=2,
        )
    )


def load_unit_checkpoint(path: str, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    model = build_unit(
        str(ckpt_args["arch"]),
        int(ckpt_args["channels"]),
        int(ckpt_args["blocks"]),
        sample_rate=int(ckpt_args.get("sample_rate", 16000)),
        n_fft=int(ckpt_args.get("n_fft", 1024)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, ckpt_args


def run_words(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_indexed_eval_items(args.manifest, args.keep_snrs, args.limit)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, ckpt_args = load_unit_checkpoint(args.checkpoint, device)
    n_fft = int(ckpt_args.get("n_fft", args.n_fft))
    hop_length = int(ckpt_args.get("hop_length", args.hop_length))
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    rec = bundle.get_model().to(device).eval()
    labels = bundle.get_labels()
    totals = {key: {"errors": 0, "words": 0} for key in ["clean", "mixed", "enhanced"]}
    by_snr = defaultdict(lambda: {key: {"errors": 0, "words": 0} for key in ["clean", "mixed", "enhanced"]})
    rows = []
    with torch.inference_mode():
        for manifest_idx, item in tqdm(items, desc="generic-units-words"):
            mixed, speech = load_eval_pair(item, args.sample_rate, manifest_idx, device)
            spec = complex_stft(mixed, n_fft=n_fft, hop_length=hop_length).unsqueeze(0)
            enhanced = complex_istft(model(spec).separated_spec[0], length=mixed.numel(), n_fft=n_fft, hop_length=hop_length)
            ref = normalize_text(item.get("text", ""))
            waves = {"clean": speech, "mixed": mixed, "enhanced": enhanced}
            row: dict[str, str | float | int] = {
                "id": item["id"],
                "manifest_index": manifest_idx,
                "snr_db": float(item["snr_db"]),
                "ref": ref,
            }
            for name, wav in waves.items():
                emissions, _ = rec(wav.unsqueeze(0))
                hyp = normalize_text(greedy_decode(emissions[0].detach().cpu(), labels))
                errors, words = word_error_count(ref, hyp)
                totals[name]["errors"] += errors
                totals[name]["words"] += words
                by_snr[float(item["snr_db"])][name]["errors"] += errors
                by_snr[float(item["snr_db"])][name]["words"] += words
                row[f"{name}_hyp"] = hyp
                row[f"{name}_errors"] = errors
                row[f"{name}_words"] = words
            rows.append(row)
    summary = {
        "manifest": args.manifest,
        "checkpoint": args.checkpoint,
        "num_items": len(rows),
        "keep_snrs": args.keep_snrs or "all",
        "overall": {
            key: {"errors": val["errors"], "words": val["words"], "wer": val["errors"] / max(1, val["words"])}
            for key, val in totals.items()
        },
        "by_snr": {
            str(snr): {
                key: {"errors": val["errors"], "words": val["words"], "wer": val["errors"] / max(1, val["words"])}
                for key, val in modes.items()
            }
            for snr, modes in sorted(by_snr.items())
        },
    }
    summary["overall"]["mixed_to_enhanced_rel_wer_reduction"] = (
        (summary["overall"]["mixed"]["wer"] - summary["overall"]["enhanced"]["wer"])
        / max(1e-8, summary["overall"]["mixed"]["wer"])
    )
    with (out_dir / "per_utterance.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def run_quality(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_indexed_eval_items(args.manifest, args.keep_snrs, args.limit)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, ckpt_args = load_unit_checkpoint(args.checkpoint, device)
    n_fft = int(ckpt_args.get("n_fft", args.n_fft))
    hop_length = int(ckpt_args.get("hop_length", args.hop_length))
    rows = []
    with torch.inference_mode():
        for manifest_idx, item in tqdm(items, desc="generic-units-quality"):
            mixed, speech = load_eval_pair(item, args.sample_rate, manifest_idx, device)
            spec = complex_stft(mixed, n_fft=n_fft, hop_length=hop_length).unsqueeze(0)
            enhanced = complex_istft(model(spec).separated_spec[0], length=mixed.numel(), n_fft=n_fft, hop_length=hop_length)
            mix_score = float(si_snr(mixed.unsqueeze(0), speech.unsqueeze(0))[0].cpu())
            est_score = float(si_snr(enhanced.unsqueeze(0), speech.unsqueeze(0))[0].cpu())
            rows.append(
                {
                    "id": item["id"],
                    "manifest_index": manifest_idx,
                    "snr_db": float(item["snr_db"]),
                    "mixture_si_snr": mix_score,
                    "estimated_si_snr": est_score,
                    "si_snr_improvement": est_score - mix_score,
                }
            )
    by_snr = defaultdict(list)
    for row in rows:
        by_snr[float(row["snr_db"])].append(float(row["si_snr_improvement"]))
    summary = {
        "manifest": args.manifest,
        "checkpoint": args.checkpoint,
        "num_items": len(rows),
        "keep_snrs": args.keep_snrs or "all",
        "overall_si_snri": sum(float(row["si_snr_improvement"]) for row in rows) / max(1, len(rows)),
        "by_snr_si_snri": {str(snr): sum(vals) / max(1, len(vals)) for snr, vals in sorted(by_snr.items())},
    }
    with (out_dir / "per_utterance.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "words", "quality"], required=True)
    parser.add_argument(
        "--arch",
        choices=[
            "tfgrid_lite",
            "phase_lite",
            "phase_harmonic_lite",
            "phase_linear_context_lite",
            "phase_shuffled_context_lite",
            "phase_harmonic_preserve_lite",
            "phase_harmonic_full_lite",
            "mp_full",
            "mp_reference_full",
            "mp_reference_harmonic_preserve",
            "mp_reference_harmonic_preserve_circular",
            "mp_reference_harmonic_only",
            "mp_reference_preserve_only",
            "mp_harmonic_only_full",
            "mp_harmonic_preserve_full",
            "mp_harmonic_full",
            "seq_lite",
        ],
        default="tfgrid_lite",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--spectral-weight", type=float, default=1.0)
    parser.add_argument("--si-snr-weight", type=float, default=0.001)
    parser.add_argument("--mrstft-weight", type=float, default=0.04)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=4000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--keep-snrs", default="-5,0,5,10", help="Comma-separated SNRs, or 'all'.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be at least 1")
    if args.mode == "train":
        train(args)
    elif args.mode == "words":
        run_words(args)
    else:
        run_quality(args)


if __name__ == "__main__":
    main()
