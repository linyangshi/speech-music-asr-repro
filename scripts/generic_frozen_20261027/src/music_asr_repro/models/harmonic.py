from __future__ import annotations

import torch
from torch import nn


def equal_temperament_frequencies(
    num_pitches: int = 88,
    a4_index: int = 49,
    a4_hz: float = 440.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return pitch frequencies for piano keys under 12-tone equal temperament."""

    pitch_ids = torch.arange(1, num_pitches + 1, device=device, dtype=dtype)
    return a4_hz * torch.pow(torch.tensor(2.0, device=device, dtype=dtype), (pitch_ids - a4_index) / 12.0)


def stft_bin_frequencies(
    sample_rate: int = 16000,
    n_fft: int = 1024,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return one-sided STFT bin center frequencies."""

    return torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, device=device, dtype=dtype)


def harmonic_band_mask(
    sample_rate: int = 16000,
    n_fft: int = 1024,
    num_pitches: int = 88,
    num_harmonics: int = 6,
    half_width_octave: float = 1.0 / 24.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a `[pitch, harmonic, freq]` mask for harmonic frequency bands."""

    freqs = stft_bin_frequencies(sample_rate=sample_rate, n_fft=n_fft, dtype=dtype)
    pitch_freqs = equal_temperament_frequencies(num_pitches=num_pitches, dtype=dtype)
    masks = []
    for pitch_hz in pitch_freqs:
        harmonic_masks = []
        for harmonic_idx in range(1, num_harmonics + 1):
            center = pitch_hz * harmonic_idx
            low = center * (2.0 ** (-half_width_octave))
            high = center * (2.0 ** half_width_octave)
            harmonic_masks.append(((freqs >= low) & (freqs <= high)).to(dtype))
        masks.append(torch.stack(harmonic_masks, dim=0))
    return torch.stack(masks, dim=0)


class HarmonicPitchEncoder(nn.Module):
    """Explicit harmonic path from Chapter 3.

    Input shape is `[batch, freq, time, 2]`, where the last dimension stores
    real and imaginary STFT channels. Output shape is `[batch, out_channels,
    time]`.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        num_pitches: int = 88,
        num_harmonics: int = 6,
        out_channels: int = 256,
        kernel_length: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.num_pitches = num_pitches
        self.num_harmonics = num_harmonics
        self.kernel_length = kernel_length or n_fft
        self.eps = eps

        mask = harmonic_band_mask(
            sample_rate=sample_rate,
            n_fft=n_fft,
            num_pitches=num_pitches,
            num_harmonics=num_harmonics,
        )
        self.register_buffer("band_mask", mask, persistent=False)
        self.register_buffer("pitch_freqs", equal_temperament_frequencies(num_pitches=num_pitches), persistent=False)
        self.register_buffer("kernel_time", torch.arange(self.kernel_length, dtype=torch.float32) / sample_rate, persistent=False)

        self.harmonic_logits = nn.Parameter(torch.zeros(num_harmonics))
        self.harmonic_decay = nn.Parameter(torch.linspace(0.0, 1.0, steps=num_harmonics))
        self.proj = nn.Sequential(
            nn.Conv1d(num_pitches, out_channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(),
        )

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    def harmonic_response(self, dtype: torch.dtype) -> torch.Tensor:
        """Return gated FFT responses for all pitch-aware harmonic kernels."""

        device = self.harmonic_logits.device
        pitch_freqs = self.pitch_freqs.to(device=device, dtype=dtype)
        time = self.kernel_time.to(device=device, dtype=dtype)
        order = torch.arange(1, self.num_harmonics + 1, device=device, dtype=dtype)
        alpha = torch.nn.functional.softplus(self.harmonic_logits).to(dtype=dtype)
        beta = torch.nn.functional.softplus(self.harmonic_decay).to(dtype=dtype)

        phase = 2.0 * torch.pi * pitch_freqs[:, None, None] * order[None, :, None] * time[None, None, :]
        envelope = torch.exp(-beta[None, :, None] * time[None, None, :])
        harmonic_kernels = alpha[None, :, None] * torch.sin(phase) * envelope
        kernels = harmonic_kernels.sum(dim=1)
        response = torch.fft.rfft(kernels, n=self.n_fft, dim=-1)
        band_union = self.band_mask.to(device=device, dtype=dtype).sum(dim=1).clamp_max(1.0)
        return response * band_union

    def forward(self, complex_spec: torch.Tensor) -> torch.Tensor:
        if complex_spec.ndim != 4 or complex_spec.size(-1) != 2:
            raise ValueError("complex_spec must have shape [batch, freq, time, 2]")
        if complex_spec.size(1) != self.n_freqs:
            raise ValueError(f"expected {self.n_freqs} frequency bins, got {complex_spec.size(1)}")

        power = complex_spec.pow(2).sum(dim=-1)
        response = self.harmonic_response(dtype=power.dtype)
        response_power = response.real.pow(2) + response.imag.pow(2)
        pitch_energy = torch.einsum("pf,bft->bpt", response_power, power)
        norm = response_power.sum(dim=-1).clamp_min(self.eps).view(1, -1, 1)
        pitch_energy = torch.log1p(pitch_energy / norm)
        return self.proj(pitch_energy)
