"""Test cross-order coincidence without increasing trainable capacity."""
import torch

from generic_aligned_units import AlignedContextLite
from generic_relation_units import frequency_permutation, order_partition


ARCHITECTURES = {
    "phase_coincidence_ordinary": "ordinary",
    "phase_coincidence_harmonic": "harmonic",
    "phase_coincidence_shuffled": "shuffled",
    "phase_coincidence_arithmetic": "arithmetic",
}
PARAMETERS = 118146


def coincidence_score(partial_power, mass):
    """Regularized geometric/arithmetic amplitude ratio over supported orders."""
    valid = mass > 0
    count = valid.sum(1)
    # Square-root compression reduces sensitivity to natural spectral roll-off.
    amplitude = (partial_power.clamp_min(0) + 1e-12).sqrt()
    mean = (amplitude * valid).sum(1) / count.clamp_min(1)
    floor = .01 * mean + 1e-6
    shifted = amplitude + floor[:, None]
    geometric = torch.exp((shifted.log() * valid).sum(1) / count.clamp_min(1))
    score = (geometric / (mean + floor)).clamp(0, 1)
    # Empty/single-order templates cannot establish cross-order coincidence.
    return torch.where(count >= 2, score, torch.ones_like(score))


class CoincidenceContextLite(AlignedContextLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024,
                 context="harmonic"):
        if context not in ARCHITECTURES.values():
            raise ValueError("Unknown coincidence control")
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                         context="ordinary" if context == "ordinary" else "harmonic", injection="mid")
        partition = order_partition(self.pitch_mask, context=context,
                                    sample_rate=sample_rate, n_fft=n_fft)
        if context == "shuffled":
            permutation = frequency_permutation(self.pitch_mask)
            self.pitch_mask = self.pitch_mask[:, permutation]
            partition = partition[:, :, permutation]
        self.register_buffer("order_mask", partition, persistent=False)
        self.context_mode = "coincidence_" + context
        self.arithmetic = context == "arithmetic"

    def harmonic_features(self, magnitude):
        mask = self.pitch_mask.to(magnitude)
        power = magnitude.square()
        pooled = torch.einsum("pf,bft->bpt", mask, power) / mask.sum(-1).clamp_min(1)[None, :, None]
        if not self.arithmetic:
            partition = self.order_mask.to(magnitude)
            mass = partition.sum(-1)[None, :, :, None]
            partial = torch.einsum("hpf,bft->bhpt", partition, power) / mass.clamp_min(1e-8)
            score = coincidence_score(partial, mass)
            pooled = pooled * (.5 + .5 * score)
        else:
            score = torch.ones_like(pooled)
        self.last_coincidence = score.detach()
        energy = torch.log1p(pooled)
        frequency_map = torch.einsum("bpt,pf->bft", energy, mask) / mask.sum(0).clamp_min(1)[None, :, None]
        frequency_map = frequency_map / (frequency_map.mean((1, 2), keepdim=True) + 1e-8)
        return energy, torch.log1p(frequency_map).unsqueeze(1)


def build_coincidence(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    return CoincidenceContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                                  context=ARCHITECTURES[arch])
