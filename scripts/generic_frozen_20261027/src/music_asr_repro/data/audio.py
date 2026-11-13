from __future__ import annotations

import torch
import torchaudio


def load_audio_mono(path: str, sample_rate: int = 16000) -> torch.Tensor:
    """Load an audio file as mono waveform `[time]` at the requested sample rate."""

    waveform, source_sr = torchaudio.load(path)
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_sr, sample_rate)
    return waveform.squeeze(0)


def crop_or_pad(waveform: torch.Tensor, num_samples: int, start: int = 0) -> torch.Tensor:
    """Crop or zero-pad a waveform to `num_samples`."""

    if waveform.numel() >= num_samples:
        max_start = waveform.numel() - num_samples
        start = min(max(start, 0), max_start)
        return waveform[start : start + num_samples]
    pad = num_samples - waveform.numel()
    return torch.nn.functional.pad(waveform, (0, pad))


def complex_stft(
    waveform: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int | None = None,
) -> torch.Tensor:
    """Return STFT as `[freq, time, 2]` real/imag tensor."""

    win_length = win_length or n_fft
    window = torch.hann_window(win_length, device=waveform.device, dtype=waveform.dtype)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
    )
    return torch.view_as_real(spec)


def complex_istft(
    spec: torch.Tensor,
    length: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int | None = None,
) -> torch.Tensor:
    """Invert `[freq, time, 2]` real/imag tensor to waveform."""

    win_length = win_length or n_fft
    window = torch.hann_window(win_length, device=spec.device, dtype=spec.dtype)
    complex_spec = torch.view_as_complex(spec.contiguous())
    return torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=length,
    )

