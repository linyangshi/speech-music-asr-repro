"""Enhance one 16 kHz mono waveform with a backed-up research checkpoint."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def enhance(wave, frontend_path, estimator_path=None):
    sys.path[:0] = [
        str(ROOT / "scripts/generic_supplement_20261101"),
        str(ROOT / "experiments/continuation"),
        str(ROOT / "experiments/continuation/helpers"),
        str(ROOT / "experiments/revision_source_r1"),
    ]
    import generic_evaluate as ev

    base = ev.runtime(ROOT / "scripts/generic_frozen_20261027")
    saved = torch.load(frontend_path, map_location="cpu", weights_only=True)
    recipe = saved["args"]
    rate = recipe.get("sample_rate", 16000)
    n_fft, hop = recipe.get("n_fft", 1024), recipe.get("hop_length", 256)
    if rate != 16000 or wave.numel() <= n_fft // 2:
        raise ValueError("Expected a 16 kHz frontend and input longer than half an STFT window")
    model = base.factory(recipe["arch"], recipe["channels"], recipe["blocks"], sample_rate=rate, n_fft=n_fft)
    model.load_state_dict(saved["model"], strict=True)
    if ev.state_hash(model.state_dict()) != saved["model_sha256"]:
        raise ValueError("Frontend state checksum mismatch")
    model.eval().to(wave.device)
    spec = base.legacy.complex_stft(wave, n_fft=n_fft, hop_length=hop).unsqueeze(0)

    if estimator_path is None:
        predicted = model(spec).separated_spec[0]
    else:
        from generic_condition_estimator_v3 import FullEstimator
        from generic_condition_repair import feature_pair
        from generic_evaluate_runtime_test import FRONTEND

        ckpt = torch.load(estimator_path, map_location="cpu", weights_only=True)
        if (ckpt["architecture"], ckpt["arm"], ckpt["step"], ckpt["smoke"]) != (
            "full_v3", "harmonic_fc", 20000, False
        ) or ckpt["variant"] not in ("sym", "asym"):
            raise ValueError("Expected a final Sym or Asym estimator checkpoint")
        if ev.sha_file(frontend_path) != FRONTEND:
            raise ValueError("The estimator requires the matching harmonic_fc seed 3407 frontend")
        mask = model.pitch_mask
        estimator = FullEstimator(ckpt["variant"], mask)
        estimator.load_state_dict(ckpt["model"], strict=True)
        torch.testing.assert_close(estimator.template_mask, mask.cpu(), rtol=0, atol=0)
        if ev.state_hash(estimator.state_dict()) != ckpt["sha256"]:
            raise ValueError("Estimator state checksum mismatch")
        estimator.eval().to(wave.device)
        magnitude = spec.square().sum(-1).clamp_min(1e-16).sqrt()
        energy, confidence = estimator(magnitude, model.harmonic_features(magnitude)[0])
        if not bool(torch.isfinite(energy).all() & torch.isfinite(confidence).all()):
            raise ValueError("Estimator produced nonfinite values")
        with patch.object(model, "harmonic_features", return_value=feature_pair(torch, energy, mask)):
            predicted = model(spec).separated_spec[0]
    output = base.legacy.complex_istft(predicted, length=wave.numel(), n_fft=n_fft, hop_length=hop)
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Frontend produced nonfinite audio")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "output", "frontend", "estimator"):
        parser.add_argument("--" + name, type=Path, required=name != "estimator")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    data, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if rate != 16000 or data.shape[1] != 1 or not np.isfinite(data).all():
        parser.error("Input must be finite, mono, and sampled at 16 kHz")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif not torch.cuda.is_available():
        parser.error("CUDA is not available")
    output = enhance(torch.from_numpy(data[:, 0]).to(args.device), args.frontend, args.estimator)
    with args.output.open("xb") as stream:
        sf.write(stream, output.cpu().numpy(), rate, format="WAV", subtype="FLOAT")


if __name__ == "__main__":
    main()
