"""Parameter-matched frequency-aligned conditioning, at two injection depths."""
import math

import torch

from generic_context_controls import ordinary_frequency_mask
from generic_units_legacy import HarmonicPhaseLite, UnitOutput


ARCHITECTURES = {
    "phase_aligned_ordinary_late": ("ordinary", "late"),
    "phase_aligned_harmonic_late": ("harmonic", "late"),
    "phase_aligned_ordinary_mid": ("ordinary", "mid"),
    "phase_aligned_harmonic_mid": ("harmonic", "mid"),
}


class AlignedContextLite(HarmonicPhaseLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024,
                 context="harmonic", injection="late"):
        if context not in ("harmonic", "ordinary") or injection not in ("mid", "late"):
            raise ValueError("Unknown context or injection position")
        if blocks < 2:
            raise ValueError("At least two blocks are needed for the matched mid/late comparison")
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
        if context == "ordinary":
            self.pitch_mask = ordinary_frequency_mask(n_fft)
        self.context_mode = "aligned_" + context + "_" + injection
        self.injection_block = blocks if injection == "late" else blocks // 2

    def aligned_projection(self, pitch_energy):
        mask = self.pitch_mask.to(pitch_energy)
        # Contract pitch channels only after placing each at its own frequency bins.
        weights = self.pitch_proj[0].weight[:, :, 0]
        spatial_weights = weights[:, :, None] * mask[None, :, :]
        projected = torch.einsum("cpf,bpt->bcft", spatial_weights, pitch_energy)
        projected = projected / mask.sum(0).clamp_min(1.0)[None, None, :, None]
        return projected + self.pitch_proj[0].bias[None, :, None, None]

    def aligned_context(self, pitch_energy, frequency_map):
        projected = self.aligned_projection(pitch_energy)
        projected = self.pitch_proj[2](self.pitch_proj[1](projected))
        return torch.cat([projected, frequency_map], dim=1)

    def forward(self, complex_spec):
        real, imag = complex_spec[..., 0], complex_spec[..., 1]
        mag = torch.sqrt(real.square() + imag.square()).clamp_min(1e-8)
        x = torch.stack([torch.log1p(mag), mag / (mag.mean((1, 2), keepdim=True) + 1e-8),
                         real / mag, imag / mag], dim=1)
        energy, frequency_map = self.harmonic_features(mag)
        context = self.aligned_context(energy, frequency_map)
        hidden = self.in_proj(x)
        for index, block in enumerate(self.blocks, start=1):
            hidden = block(hidden)
            if index == self.injection_block:
                hidden = hidden * (1 + torch.tanh(self.harmonic_gain(context))) + self.harmonic_bias(context)
        scale = 2 * torch.sigmoid(self.mag_head(hidden)).squeeze(1)
        delta = .5 * math.pi * torch.tanh(self.phase_head(hidden)).squeeze(1)
        enhanced_mag = mag * scale
        enhanced_phase = torch.atan2(imag, real) + delta
        result = torch.stack([enhanced_mag * enhanced_phase.cos(), enhanced_mag * enhanced_phase.sin()], dim=-1)
        return UnitOutput(separated_spec=result)


def build_aligned(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    context, injection = ARCHITECTURES[arch]
    return AlignedContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                              context=context, injection=injection)
