"""Retain harmonic order before frequency-aligned, parameter-matched FiLM."""
import torch
from torch import nn

from generic_aligned_units import AlignedContextLite


ARCHITECTURES = {
    "phase_relation_ordinary": "ordinary",
    "phase_relation_harmonic": "harmonic",
    "phase_relation_shuffled": "shuffled",
    "phase_relation_collapsed": "collapsed",
}
PARAMETERS = 118308
ORDERS = 6
SHUFFLE_SEED = 3407


def frequency_permutation(mask):
    """Randomize topology within equal-coverage strata, not spectral coverage."""
    coverage = mask.sum(0)
    permutation = torch.arange(mask.shape[-1])
    generator = torch.Generator().manual_seed(SHUFFLE_SEED)
    for value in torch.unique(coverage, sorted=True):
        indices = torch.nonzero(coverage == value, as_tuple=False).flatten()
        permutation[indices] = indices[torch.randperm(len(indices), generator=generator)]
    return permutation


def order_partition(union, *, context, sample_rate=16000, n_fft=1024):
    """Split each existing union mask without changing its frequency mass."""
    if context == "ordinary":
        raw = torch.zeros(ORDERS, *union.shape)
        for pitch, row in enumerate(union):
            indices = torch.nonzero(row > 0, as_tuple=False).flatten()
            for order, chunk in enumerate(torch.tensor_split(indices, ORDERS)):
                raw[order, pitch, chunk] = 1
    else:
        frequencies = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
        pitches = 440 * 2 ** ((torch.arange(1, 89) - 49) / 12)
        centers = torch.arange(1, ORDERS + 1)[:, None] * pitches[None, :]
        raw = ((frequencies[None, None, :] >= centers[:, :, None] * 2 ** (-1 / 24)) &
               (frequencies[None, None, :] <= centers[:, :, None] * 2 ** (1 / 24))).float()
    total = raw.sum(0)
    if not torch.all((total > 0) | (union == 0)):
        raise ValueError("Order masks failed to cover the original union")
    return raw / total.clamp_min(1)[None, :, :] * union[None, :, :]


class RelationContextLite(AlignedContextLite):
    def __init__(self, channels=32, blocks=6, *, sample_rate=16000, n_fft=1024,
                 context="harmonic"):
        if context not in ARCHITECTURES.values():
            raise ValueError("Unknown relation control")
        super().__init__(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                         context="ordinary" if context == "ordinary" else "harmonic", injection="mid")
        partition = order_partition(self.pitch_mask, context=context, sample_rate=sample_rate, n_fft=n_fft)
        if context == "shuffled":
            permutation = frequency_permutation(self.pitch_mask)
            self.pitch_mask = self.pitch_mask[:, permutation]
            partition = partition[:, :, permutation]
        self.register_buffer("order_mask", partition, persistent=False)
        self.context_mode = "relation_" + context
        self.collapsed = context == "collapsed"
        self.harmonic_relation = nn.Sequential(nn.Conv2d(ORDERS, 12, 1), nn.SiLU(), nn.Conv2d(12, ORDERS, 1))
        nn.init.zeros_(self.harmonic_relation[-1].weight)
        nn.init.zeros_(self.harmonic_relation[-1].bias)

    def order_features(self, magnitude):
        partition = self.order_mask.to(magnitude)
        mass = partition.sum(-1)[None, :, :, None]
        partial = torch.einsum("hpf,bft->bhpt", partition, magnitude.square()) / mass.clamp_min(1e-8)
        conditioning = partial
        if self.collapsed:
            mean = (partial * mass).sum(1, keepdim=True) / mass.sum(1, keepdim=True).clamp_min(1e-8)
            conditioning = mean.expand_as(partial) * (mass > 0)
        compressed = torch.log1p(conditioning)
        valid = mass > 0
        mean = compressed.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        relations = compressed / (mean + 1e-8)
        return partial, mass, relations

    def harmonic_features(self, magnitude):
        partial, mass, relations = self.order_features(magnitude)
        gate = 1 + .5 * torch.tanh(self.harmonic_relation(relations))
        # Unit gates exactly recover the existing unwhitened union-power pooling.
        denominator = self.pitch_mask.to(magnitude).sum(-1).clamp_min(1)[None, :, None]
        energy = torch.log1p((partial * gate * mass).sum(1) / denominator)
        mask = self.pitch_mask.to(magnitude)
        frequency_map = torch.einsum("bpt,pf->bft", energy, mask) / mask.sum(0).clamp_min(1)[None, :, None]
        frequency_map = frequency_map / (frequency_map.mean((1, 2), keepdim=True) + 1e-8)
        return energy, torch.log1p(frequency_map).unsqueeze(1)


def build_relation(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    return RelationContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                               context=ARCHITECTURES[arch])
