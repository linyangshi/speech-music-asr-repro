"""Standalone Wav2Vec 2.0 Base shallow feature-consistency (FC) loss.

Replaces the missing `generic_refinement_20261027/generic_feature_training.py`
so Stage-3 fine-tuning, wide-backbone controls, and new baselines (MP-SENet,
DCCRN, Conv-TasNet+FC) share the exact same frozen teacher objective from Eq. (15).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Wav2Vec2ShallowFCLoss(nn.Module):
    """Mean MSE across the first `num_layers` Transformer layers after per-frame LayerNorm."""

    def __init__(self, num_layers: int = 3, device: str | torch.device = "cuda") -> None:
        super().__init__()
        import torchaudio

        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        teacher = bundle.get_model().to(device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        self.teacher = teacher
        self.num_layers = num_layers

    def train(self, mode: bool = True):
        # Always keep the frozen SSL teacher in eval mode.
        super().train(False)
        self.teacher.eval()
        return self

    @staticmethod
    def _norm(feat: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(feat, (feat.shape[-1],), weight=None, bias=None, eps=1e-5)

    def forward(self, enhanced: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        if enhanced.ndim != 2 or clean.ndim != 2 or enhanced.shape != clean.shape:
            raise ValueError("Expected aligned [batch, time] waveforms for FC loss")
        self.teacher.eval()
        enh_feats, _ = self.teacher.extract_features(enhanced, num_layers=self.num_layers)
        with torch.no_grad():
            clean_feats, _ = self.teacher.extract_features(clean, num_layers=self.num_layers)
        losses = [
            F.mse_loss(self._norm(e), self._norm(c.detach()))
            for e, c in zip(enh_feats, clean_feats)
        ]
        return sum(losses) / len(losses)


def fc_weight_at(step: int, target_weight: float = 0.02, ramp_steps: int = 500) -> float:
    """Linear warmup schedule: lambda(u) = target_weight * min(1, (step + 1) / ramp_steps)."""
    if target_weight <= 0.0:
        return 0.0
    if ramp_steps <= 0:
        return float(target_weight)
    return float(target_weight) * min(1.0, float(step + 1) / float(ramp_steps))
