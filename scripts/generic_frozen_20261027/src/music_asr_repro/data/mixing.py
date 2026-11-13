from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MixResult:
    """Container returned by controlled-SNR mixing."""

    mixture: torch.Tensor
    speech: torch.Tensor
    noise: torch.Tensor
    scaled_noise: torch.Tensor
    snr_db: float
    scale: torch.Tensor


def signal_energy(waveform: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Return sum-of-squares energy over the last dimension."""

    return waveform.pow(2).sum(dim=-1).clamp_min(eps)


def measure_snr_db(speech: torch.Tensor, noise: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Measure SNR in dB using last-dimension energies."""

    speech_energy = signal_energy(speech, eps=eps)
    noise_energy = signal_energy(noise, eps=eps)
    return 10.0 * torch.log10(speech_energy / noise_energy)


def crop_or_repeat(noise: torch.Tensor, target_length: int, start: int = 0) -> torch.Tensor:
    """Crop a noise waveform to length or repeat it if it is too short."""

    if noise.size(-1) == target_length:
        return noise
    if noise.size(-1) > target_length:
        max_start = noise.size(-1) - target_length
        start = min(max(start, 0), max_start)
        return noise[..., start : start + target_length]

    repeat = (target_length + noise.size(-1) - 1) // noise.size(-1)
    repeat_shape = [1] * noise.ndim
    repeat_shape[-1] = repeat
    tiled = noise.repeat(*repeat_shape)
    return tiled[..., :target_length]


def scale_noise_to_snr(
    speech: torch.Tensor,
    noise: torch.Tensor,
    snr_db: float,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale noise so that `speech / scaled_noise` has the requested SNR.

    The thesis defines the music scale factor as:

    `alpha = sqrt(E_s / (10 ** (SNR / 10) * E_m))`.
    """

    speech_energy = signal_energy(speech, eps=eps)
    noise_energy = signal_energy(noise, eps=eps)
    target_ratio = torch.as_tensor(10.0 ** (snr_db / 10.0), dtype=speech.dtype, device=speech.device)
    scale = torch.sqrt(speech_energy / (target_ratio * noise_energy))
    while scale.ndim < noise.ndim:
        scale = scale.unsqueeze(-1)
    return noise * scale, scale.squeeze()


def mix_at_snr(
    speech: torch.Tensor,
    noise: torch.Tensor,
    snr_db: float,
    start: int = 0,
    eps: float = 1e-12,
) -> MixResult:
    """Create a controlled-SNR speech/music mixture."""

    aligned_noise = crop_or_repeat(noise, speech.size(-1), start=start)
    scaled_noise, scale = scale_noise_to_snr(speech, aligned_noise, snr_db=snr_db, eps=eps)
    mixture = speech + scaled_noise
    return MixResult(
        mixture=mixture,
        speech=speech,
        noise=aligned_noise,
        scaled_noise=scaled_noise,
        snr_db=snr_db,
        scale=scale,
    )
