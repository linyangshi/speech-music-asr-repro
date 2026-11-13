from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .baselines import NoFusionGateSeparator, NoHarmonicSeparator, NoImplicitSeparator, SimpleComplexMaskSeparator
from .dual_path_separator import (
    DualPathSeparator,
    DualPathTCNNoiseConditionedResidualHarmonicSeparator,
    DualPathTCNResidualHarmonicSeparator,
    DualPathTCNSeparator,
)

MODEL_TYPES = (
    "dual_path",
    "dual_path_tcn_implicit",
    "dual_path_tcn_residual_harmonic",
    "dual_path_tcn_noise_conditioned_residual_harmonic",
    "simple_mask",
    "no_harmonic",
    "no_implicit",
    "no_fusion_gate",
)


def build_separator_model(
    model_type: str,
    *,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    channels: int = 256,
    num_subbands: int = 24,
) -> nn.Module:
    if model_type == "dual_path":
        return DualPathSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "dual_path_tcn_implicit":
        return DualPathTCNSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "dual_path_tcn_residual_harmonic":
        return DualPathTCNResidualHarmonicSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "dual_path_tcn_noise_conditioned_residual_harmonic":
        return DualPathTCNNoiseConditionedResidualHarmonicSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "simple_mask":
        return SimpleComplexMaskSeparator(sample_rate=sample_rate, n_fft=n_fft, channels=channels)
    if model_type == "no_harmonic":
        return NoHarmonicSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "no_implicit":
        return NoImplicitSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    if model_type == "no_fusion_gate":
        return NoFusionGateSeparator(
            sample_rate=sample_rate,
            n_fft=n_fft,
            channels=channels,
            num_subbands=num_subbands,
        )
    raise ValueError(f"unknown model_type: {model_type}")


def build_separator_from_checkpoint(checkpoint: dict[str, Any], fallback: Any | None = None) -> nn.Module:
    ckpt_args = checkpoint.get("args", {})
    model_type = str(ckpt_args.get("model_type", getattr(fallback, "model_type", "dual_path")))
    sample_rate = int(ckpt_args.get("sample_rate", getattr(fallback, "sample_rate", 16000)))
    n_fft = int(ckpt_args.get("n_fft", getattr(fallback, "n_fft", 1024)))
    channels = int(ckpt_args.get("channels", getattr(fallback, "channels", 256)))
    num_subbands = int(ckpt_args.get("num_subbands", getattr(fallback, "num_subbands", 24)))
    model = build_separator_model(
        model_type,
        sample_rate=sample_rate,
        n_fft=n_fft,
        channels=channels,
        num_subbands=num_subbands,
    )
    model.load_state_dict(checkpoint["model"])
    return model


def load_separator_checkpoint(checkpoint_path: str, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_separator_from_checkpoint(checkpoint).to(device)
    model.eval()
    return model, checkpoint.get("args", {})
