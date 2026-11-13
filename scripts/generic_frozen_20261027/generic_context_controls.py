"""Parameter-matched ordinary spectral conditioning for the legacy phase model.

The ordinary branch uses 88 uniformly spaced, overlapping triangular filters
on the linear FFT-frequency axis, including DC and the highest FFT bin. Unlike
the legacy disjoint rectangular ``linear_band`` control, bins are softly shared
between adjacent centers. There are no pitch frequencies, harmonic multiples,
or pitch-channel permutations. The legacy power pooling, log compression,
normalized frequency-map backprojection, 88->C projection and FiLM are reused.

At C=32 and six blocks both models have 118146 trainable parameters. Only the
nonpersistent ``pitch_mask`` buffer changes: all trainable layers, construction
order, output heads and zero initialization remain exactly as in the harmonic
model. Checkpoints must retain the architecture name separately because this
buffer, like the legacy harmonic mask, is not stored in ``state_dict``.
"""

from __future__ import annotations

import torch
from torch import nn

from generic_units_legacy import HarmonicPhaseLite


def ordinary_frequency_mask(n_fft: int = 1024, num_bands: int = 88) -> torch.Tensor:
    """Return deterministic linear-frequency triangular weights [bands, bins].

    Each triangle reaches zero at its neighboring centers. On coarse FFT grids
    its half-width is at least one bin, so every context channel still receives
    input even when there are fewer FFT bins than context channels. Row pooling
    and column backprojection normalization are performed by the legacy model.
    """
    if n_fft < 2:
        raise ValueError("n_fft must be at least 2")
    if num_bands < 2:
        raise ValueError("num_bands must be at least 2")
    freq_bins = n_fft // 2 + 1
    centers = torch.linspace(0.0, float(freq_bins - 1), num_bands)
    bins = torch.arange(freq_bins, dtype=centers.dtype, device=centers.device)
    half_width = max(float(freq_bins - 1) / (num_bands - 1), 1.0)
    return (1.0 - (centers[:, None] - bins[None, :]).abs() / half_width).clamp_min(0.0)


class OrdinaryContextPhaseLite(HarmonicPhaseLite):
    """Harmonic-only architecture with a fixed non-harmonic context operator."""

    def __init__(
        self,
        channels: int = 32,
        blocks: int = 6,
        *,
        sample_rate: int = 16000,
        n_fft: int = 1024,
    ) -> None:
        mask = ordinary_frequency_mask(n_fft=n_fft)
        # Do not reconstruct layers: identical RNG consumption preserves paired init.
        super().__init__(
            channels=channels, blocks=blocks, sample_rate=sample_rate, n_fft=n_fft
        )
        self.pitch_mask = mask.to(
            device=self.pitch_mask.device, dtype=self.pitch_mask.dtype
        )
        self.context_mode = "ordinary"


def build_control(
    arch: str,
    channels: int,
    blocks: int,
    sample_rate: int = 16000,
    n_fft: int = 1024,
) -> nn.Module | None:
    """Build the new ordinary control, or return None for legacy factory dispatch.

    In particular, ``phase_linear_context_lite`` and
    ``phase_shuffled_context_lite`` remain owned by the existing factory. The
    latter shuffles FFT-frequency columns, not merely pitch-channel rows.
    """
    if arch != "phase_ordinary_context_lite":
        return None
    return OrdinaryContextPhaseLite(
        channels=channels, blocks=blocks, sample_rate=sample_rate, n_fft=n_fft
    )
