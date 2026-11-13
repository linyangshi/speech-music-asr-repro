"""Parameter-free spectral contrast and persistence for matched conditioning."""
import torch
from torch.nn import functional as F

from generic_aligned_units import AlignedContextLite


ARCHITECTURES = {
    "phase_refined_ordinary_contrast": ("ordinary", False),
    "phase_refined_harmonic_contrast": ("harmonic", False),
    "phase_refined_ordinary_persistent": ("ordinary", True),
    "phase_refined_harmonic_persistent": ("harmonic", True),
}


def relative_power(magnitude):
    power = magnitude.square()
    batch, frequencies, frames = power.shape
    flattened = power.transpose(1, 2).reshape(batch * frames, 1, frequencies)
    envelope = F.avg_pool1d(F.pad(flattened, (15, 15), mode="replicate"), 31, stride=1)
    envelope = envelope.reshape(batch, frames, frequencies).transpose(1, 2)
    floor = power.mean(1, keepdim=True) * 1e-3 + 1e-8
    return (power / (envelope + floor)).clamp(max=20.)


def persistent_energy(energy):
    smoothed = F.avg_pool1d(F.pad(energy, (4, 4), mode="replicate"), 9, stride=1)
    agreement = torch.minimum(energy, smoothed) / (torch.maximum(energy, smoothed) + 1e-8)
    return energy * (.5 + .5 * agreement)


class RefinedContextLite(AlignedContextLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024,
                 context="harmonic", persistence=False):
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                         context=context, injection="mid")
        self.persistence = persistence
        self.context_mode = "refined_" + context + ("_persistent" if persistence else "_contrast")

    def harmonic_features(self, magnitude):
        mask = self.pitch_mask.to(magnitude)
        power = relative_power(magnitude)
        energy = torch.einsum("pf,bft->bpt", mask, power) / mask.sum(-1).clamp_min(1)[None, :, None]
        energy = torch.log1p(energy)
        if self.persistence:
            energy = persistent_energy(energy)
        frequency_map = torch.einsum("bpt,pf->bft", energy, mask) / mask.sum(0).clamp_min(1)[None, :, None]
        frequency_map = frequency_map / (frequency_map.mean((1, 2), keepdim=True) + 1e-8)
        return energy, torch.log1p(frequency_map).unsqueeze(1)


def build_refined(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    context, persistence = ARCHITECTURES[arch]
    return RefinedContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                              context=context, persistence=persistence)
