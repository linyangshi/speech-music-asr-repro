"""Resolution-aware harmonic conditioning with parameter-matched controls."""
import torch
from torch.nn import functional as F

from generic_context_controls import ordinary_frequency_mask
from generic_units_legacy import HarmonicPhaseLite


ARCHITECTURES = {
    "phase_soft_harmonic_lite": ("soft_harmonic", False),
    "phase_whitened_harmonic_lite": ("soft_harmonic", True),
    "phase_whitened_ordinary_lite": ("ordinary", True),
}


def soft_harmonic_mask(sample_rate=16000, n_fft=1024, num_pitches=88):
    if sample_rate <= 0 or n_fft < 2 or num_pitches < 1:
        raise ValueError("Positive sample rate, FFT >= 2 and pitch count are required")
    frequencies = torch.arange(n_fft // 2 + 1, dtype=torch.float32) * sample_rate / n_fft
    pitches = 440.0 * 2.0 ** ((torch.arange(1, num_pitches + 1) - 49.0) / 12.0)
    result = torch.zeros(num_pitches, frequencies.numel())
    for harmonic in range(1, 7):
        centers = pitches[:, None] * harmonic
        # A one-bin minimum avoids empty sub-bin pitch/harmonic windows.
        widths = (centers * (2.0 ** (1.0 / 24.0) - 1.0)).clamp_min(sample_rate / n_fft)
        triangle = (1.0 - (frequencies[None, :] - centers).abs() / widths).clamp_min(0.0)
        valid = (centers <= sample_rate / 2.0).to(triangle.dtype)
        result += triangle * valid / harmonic
    return result


class SpectralContextLite(HarmonicPhaseLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024,
                 context="soft_harmonic", whiten=False):
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
        self.pitch_mask = (soft_harmonic_mask(sample_rate, n_fft) if context == "soft_harmonic"
                           else ordinary_frequency_mask(n_fft))
        self.context_mode = context + ("_whitened" if whiten else "")
        self.whiten = whiten

    def harmonic_features(self, mag):
        mask = self.pitch_mask.to(device=mag.device, dtype=mag.dtype)
        power = mag.square()
        if self.whiten:
            # Remove the local spectral envelope without using clean speech or labels.
            batch, frequencies, frames = power.shape
            flattened = power.transpose(1, 2).reshape(batch * frames, 1, frequencies)
            envelope = F.avg_pool1d(flattened, 31, stride=1, padding=15, count_include_pad=False)
            envelope = envelope.reshape(batch, frames, frequencies).transpose(1, 2)
            floor = power.mean(dim=1, keepdim=True) * 1e-4 + 1e-8
            power = power / (envelope + floor)
        energy = torch.einsum("pf,bft->bpt", mask, power) / mask.sum(-1)[None, :, None].clamp_min(1e-8)
        energy = torch.log1p(energy)
        frequency_map = torch.einsum("bpt,pf->bft", energy, mask) / mask.sum(0)[None, :, None].clamp_min(1e-8)
        frequency_map = frequency_map / (frequency_map.mean((1, 2), keepdim=True) + 1e-8)
        return energy, torch.log1p(frequency_map).unsqueeze(1)


def build_variant(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    context, whiten = ARCHITECTURES[arch]
    return SpectralContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                               context=context, whiten=whiten)
