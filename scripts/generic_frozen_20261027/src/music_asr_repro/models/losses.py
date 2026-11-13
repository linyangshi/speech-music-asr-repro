from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def si_snr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Scale-invariant signal-to-noise ratio in dB.

    Shapes are `[batch, time]` or any shape where the last dimension is time.
    """

    if estimate.shape != target.shape:
        raise ValueError("estimate and target must have the same shape")
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    projection = (estimate * target).sum(dim=-1, keepdim=True) * target
    projection = projection / target.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps)
    noise = estimate - projection
    ratio = projection.pow(2).sum(dim=-1) / noise.pow(2).sum(dim=-1).clamp_min(eps)
    return 10.0 * torch.log10(ratio.clamp_min(eps))


def si_snr_loss(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative SI-SNR loss."""

    return -si_snr(estimate, target, eps=eps).mean()


def spectral_consistency_loss(
    estimated_spec: torch.Tensor,
    target_spec: torch.Tensor,
    loss_type: str = "l1",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Magnitude and complex-spectrum consistency loss."""

    if estimated_spec.shape != target_spec.shape:
        raise ValueError("estimated_spec and target_spec must have the same shape")
    if estimated_spec.size(-1) != 2:
        raise ValueError("spectra must use real/imag channels in the last dimension")

    estimated_mag = estimated_spec.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
    target_mag = target_spec.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
    if loss_type == "l1":
        return F.l1_loss(estimated_spec, target_spec) + F.l1_loss(estimated_mag, target_mag)
    if loss_type == "mse":
        return F.mse_loss(estimated_spec, target_spec) + F.mse_loss(estimated_mag, target_mag)
    raise ValueError(f"unsupported loss_type: {loss_type}")


def _reflect_pad_for_stft(wave: torch.Tensor, padding: int) -> torch.Tensor:
    if padding >= wave.size(-1):
        raise RuntimeError("reflect padding must be smaller than the waveform length")
    # Slice backward avoids CUDA reflection_pad1d_backward's atomic accumulation.
    return torch.cat(
        (wave[..., 1:padding + 1].flip(-1), wave,
         wave[..., -padding - 1:-1].flip(-1)),
        dim=-1,
    )


def _spectral_stft(
    wave: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
) -> torch.Tensor:
    options = {}
    if wave.is_cuda and torch.are_deterministic_algorithms_enabled():
        wave = _reflect_pad_for_stft(wave, n_fft // 2)
        options["center"] = False
    return torch.stft(
        wave,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
        **options,
    )


def multi_resolution_stft_loss(
    estimate: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: tuple[int, ...] = (512, 1024, 2048),
    hop_divisor: int = 4,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Multi-resolution magnitude loss for waveform-level spectral detail."""

    if estimate.shape != target.shape:
        raise ValueError("estimate and target must have the same shape")
    total = estimate.new_zeros(())
    for n_fft in fft_sizes:
        hop_length = max(1, n_fft // hop_divisor)
        window = torch.hann_window(n_fft, device=estimate.device, dtype=estimate.dtype)
        est_spec = _spectral_stft(
            estimate,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
        )
        tgt_spec = _spectral_stft(
            target,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
        )
        est_mag = est_spec.abs().clamp_min(eps)
        tgt_mag = tgt_spec.abs().clamp_min(eps)
        total = total + F.l1_loss(est_mag, tgt_mag) + F.l1_loss(est_mag.log(), tgt_mag.log())
    return total / len(fft_sizes)


def semantic_cosine_regularization(
    predicted_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cosine-distance regularization for decoder/graph embeddings."""

    if predicted_embeddings.shape != target_embeddings.shape:
        raise ValueError("predicted_embeddings and target_embeddings must have the same shape")
    cosine = F.cosine_similarity(predicted_embeddings, target_embeddings, dim=-1, eps=eps)
    loss = 1.0 - cosine
    if mask is not None:
        loss = loss * mask.to(dtype=loss.dtype)
        return loss.sum() / mask.to(dtype=loss.dtype).sum().clamp_min(1.0)
    return loss.mean()


class DynamicUncertaintyLoss(nn.Module):
    """Dynamic multi-task weighting using learnable log variances."""

    def __init__(self, task_names: list[str]) -> None:
        super().__init__()
        if not task_names:
            raise ValueError("task_names must be non-empty")
        self.task_names = list(task_names)
        self.log_vars = nn.ParameterDict({name: nn.Parameter(torch.zeros(())) for name in self.task_names})

    def forward(self, losses: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        missing = [name for name in self.task_names if name not in losses]
        if missing:
            raise KeyError(f"missing losses for tasks: {missing}")

        total = torch.zeros((), device=next(iter(losses.values())).device)
        parts: dict[str, torch.Tensor] = {}
        for name in self.task_names:
            log_var = self.log_vars[name]
            weighted = torch.exp(-log_var) * losses[name] + log_var
            parts[name] = weighted.detach()
            total = total + weighted
        return total, parts


def hybrid_ctc_attention_loss(
    ctc_logits: torch.Tensor,
    attn_logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
    ctc_weight: float = 0.3,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Hybrid CTC/attention loss for an encoder-decoder ASR model."""

    if not 0.0 <= ctc_weight <= 1.0:
        raise ValueError("ctc_weight must be in [0, 1]")
    log_probs = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1)
    ctc = F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=blank_id,
        zero_infinity=True,
    )
    vocab_size = attn_logits.size(-1)
    attention = F.cross_entropy(attn_logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=ignore_index)
    return ctc_weight * ctc + (1.0 - ctc_weight) * attention
