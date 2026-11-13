"""Music-attribution conditioning with the existing parameter budget."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from generic_aligned_units import AlignedContextLite


ARCHITECTURES = {
    "phase_attributed_ordinary_late": ("ordinary", "late"),
    "phase_attributed_harmonic_late": ("harmonic", "late"),
    "phase_attributed_ordinary_mid": ("ordinary", "mid"),
    "phase_attributed_harmonic_mid": ("harmonic", "mid"),
}


@dataclass
class AttributionOutput:
    separated_spec: torch.Tensor
    music_logits: torch.Tensor


def music_attribution_loss(logits, mixture_spec, speech_spec):
    # The unchanged loader uses an additive mixture without post-mix rescaling.
    # The target is training-only; bins without either source have no label.
    with torch.no_grad():
        music_power = (mixture_spec - speech_spec).square().sum(-1)
        speech_power = speech_spec.square().sum(-1)
        total = music_power + speech_power
        floor = total.amax((1, 2), keepdim=True) * 1e-6 + 1e-12
        valid = (total > floor).to(total.dtype)
        target = music_power / total.clamp_min(1e-12)
    if logits.shape != target.shape:
        raise ValueError("Music logits and source spectra must have identical B,F,T shapes")
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


class AttributedContextLite(AlignedContextLite):
    def aligned_context(self, pitch_energy, frequency_map):
        normalized = self.pitch_proj[1](self.aligned_projection(pitch_energy))
        # Fixed readout reuses channel zero: no new trainable predictor or head.
        self._music_logits = normalized[:, 0]
        confidence = torch.sigmoid(self._music_logits).unsqueeze(1)
        projected = self.pitch_proj[2](normalized)
        return torch.cat([projected * confidence, frequency_map * confidence], dim=1)

    def forward(self, complex_spec):
        output = super().forward(complex_spec)
        logits = self._music_logits
        self._music_logits = None
        return AttributionOutput(output.separated_spec, logits)


def build_attributed(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    context, injection = ARCHITECTURES[arch]
    model = AttributedContextLite(channels, blocks, sample_rate=sample_rate, n_fft=n_fft,
                                  context=context, injection=injection)
    model.context_mode = "attributed_" + context + "_" + injection
    return model
