"""Parameterized training script for Neurocomputing Phase-2 Estimator Ablations.

Reuses the exact `FullEstimator` architecture and frozen base frontend (e.g.
`frontend_harmonic_fc_seed3407_step12000.pt`, or `ordinary_fc` / `shuffled_fc`
for Table 5 Test-set evaluation), while exposing:
  --eta        : asymmetric underestimation penalty weight (1.0, 1.5, 2.0, 3.0, 4.0)
  --tau        : active speech template threshold (0.05, 0.1, 0.2)
  --aux-weight : auxiliary error-aware confidence BCE weight (0.1 vs 0.0 ablation)

Features:
  - Fast PyTorch DataLoader on local SSD (`train-clean-100` + 462 MUSAN train tracks).
  - Periodic checkpointing (`latest.pt`) to Google Drive with automatic resume.
  - Saves final checkpoint in the exact format compatible with `eval_suite.py`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio

REPO_ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
SNRS = (-5.0, 0.0, 5.0, 10.0)


def _ensure_imports() -> None:
    for p in (
        str(REPO_ROOT / "scripts/generic_supplement_20261101"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027/src"),
        str(REPO_ROOT / "experiments/revision_source_r1"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_crop_16k(path: Path, target_samples: int, rng: random.Random) -> torch.Tensor:
    try:
        info = torchaudio.info(str(path))
        sr = info.sample_rate
        total = info.num_frames
        need = int(target_samples * sr / RATE) + 256
        if total > need:
            start = rng.randrange(0, total - need)
            wave, sr = torchaudio.load(str(path), frame_offset=start, num_frames=need)
        else:
            wave, sr = torchaudio.load(str(path))
    except Exception:
        wave, sr = torchaudio.load(str(path))
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if sr != RATE:
        wave = torchaudio.functional.resample(wave, sr, RATE)
    wave = wave.squeeze(0).to(torch.float32)
    if wave.numel() > target_samples:
        start = rng.randrange(0, wave.numel() - target_samples + 1)
        wave = wave[start : start + target_samples]
    elif wave.numel() < target_samples:
        reps = (target_samples + wave.numel() - 1) // max(1, wave.numel())
        wave = wave.repeat(reps)[:target_samples]
    return wave.contiguous()


class SpeechMusicMixDataset(Dataset):
    """On-the-fly deterministic-length 3s speech + MUSAN-train music mixer."""

    def __init__(
        self,
        speech_files: list[Path],
        music_files: list[Path],
        seconds: float = 3.0,
        epoch_samples: int = 240_000,
        seed: int = 3407,
    ) -> None:
        self.speech_files = speech_files
        self.music_files = music_files
        self.target_samples = int(round(seconds * RATE))
        self.epoch_samples = epoch_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed * 1_000_003 + idx)
        s_path = self.speech_files[rng.randrange(len(self.speech_files))]
        m_path = self.music_files[rng.randrange(len(self.music_files))]
        speech = _load_crop_16k(s_path, self.target_samples, rng)
        music = _load_crop_16k(m_path, self.target_samples, rng)
        snr_db = SNRS[rng.randrange(len(SNRS))]

        e_s = speech.pow(2).sum().clamp_min(1e-12)
        e_m = music.pow(2).sum().clamp_min(1e-12)
        scale = torch.sqrt(e_s / ((10.0 ** (snr_db / 10.0)) * e_m))
        mixture = speech + music * scale
        return mixture, speech


def parameterized_objective(
    predicted: torch.Tensor,
    confidence: torch.Tensor,
    clean: torch.Tensor,
    eta: float,
    tau: float,
    aux_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    error = predicted - clean
    if eta != 1.0:
        active = clean > tau
        weight = 1.0 + (eta - 1.0) * ((error < 0) & active).to(error.dtype)
    else:
        weight = 1.0
    tpl_loss = (error.abs() * weight).mean()
    if aux_weight > 0.0:
        label = torch.exp(-error.detach().abs() / 0.5)
        aux_loss = F.binary_cross_entropy_with_logits(confidence, label)
        total = tpl_loss + aux_weight * aux_loss
    else:
        aux_loss = tpl_loss.new_zeros(())
        total = tpl_loss
    return total, tpl_loss, aux_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", type=Path, required=True, help="Frozen base frontend checkpoint (.pt)")
    parser.add_argument("--speech-dir", type=Path, required=True, help="LibriSpeech train-clean-100 directory")
    parser.add_argument("--musan-music-dir", type=Path, required=True, help="MUSAN music directory (660 wavs)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eta", type=float, default=2.0)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()

    _ensure_imports()
    import generic_evaluate as ev
    from generic_condition_estimator_v3 import FullEstimator
    from neurocom_ext.build_manifests import scan_interference, scan_librispeech

    args.out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = args.out_dir / f"checkpoint_step{args.steps}.pt"
    if final_ckpt.exists():
        print(f"[skip] Already trained: {final_ckpt}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Load frozen frontend to get exact pitch_mask & STFT settings
    base = ev.runtime(REPO_ROOT / "scripts/generic_frozen_20261027")
    saved = torch.load(args.frontend, map_location="cpu", weights_only=True)
    recipe = saved["args"]
    n_fft = int(recipe.get("n_fft", 1024))
    hop = int(recipe.get("hop_length", 256))
    frontend = base.factory(
        recipe["arch"], recipe["channels"], recipe["blocks"], sample_rate=RATE, n_fft=n_fft
    )
    frontend.load_state_dict(saved["model"], strict=True)
    frontend.eval().requires_grad_(False).to(device)
    mask = frontend.pitch_mask.detach().cpu().float().clone()

    variant_tag = "sym" if abs(args.eta - 1.0) < 1e-6 else "asym"
    estimator = FullEstimator(variant_tag, mask).to(device)
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Auto-resume from latest.pt if Colab disconnected mid-training
    latest_path = args.out_dir / "latest.pt"
    start_step = 0
    if latest_path.exists():
        state = torch.load(latest_path, map_location=device, weights_only=False)
        estimator.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        print(f"[resume] Resuming from step {start_step} -> {args.steps}")

    # Scan train-clean-100 and exact 462 MUSAN train split
    speech_rows = scan_librispeech(args.speech_dir)
    speech_files = [Path(r["speech_audio"]) for r in speech_rows]
    music_files = scan_interference(args.musan_music_dir, "musan_music_test", musan_split="train")
    print(f"[data] speech={len(speech_files)}, music_train={len(music_files)}, eta={args.eta}, tau={args.tau}, aux={args.aux_weight}")

    dataset = SpeechMusicMixDataset(
        speech_files=speech_files,
        music_files=music_files,
        seconds=3.0,
        epoch_samples=(args.steps - start_step + 10) * args.batch_size,
        seed=args.seed + start_step,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    estimator.train()
    t0 = time.monotonic()
    running_loss, running_tpl, running_aux, count = 0.0, 0.0, 0.0, 0
    step = start_step

    for mixed, clean in loader:
        if step >= args.steps:
            break
        mixed = mixed.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)

        with torch.no_grad():
            mix_spec = torch.stack([base.legacy.complex_stft(w, n_fft=n_fft, hop_length=hop) for w in mixed])
            cln_spec = torch.stack([base.legacy.complex_stft(w, n_fft=n_fft, hop_length=hop) for w in clean])
            mix_mag = mix_spec.square().sum(-1).clamp_min(1e-16).sqrt()
            cln_mag = cln_spec.square().sum(-1).clamp_min(1e-16).sqrt()
            mix_tpl = frontend.harmonic_features(mix_mag)[0]
            cln_tpl = frontend.harmonic_features(cln_mag)[0]

        optimizer.zero_grad(set_to_none=True)
        pred_tpl, conf = estimator(mix_mag, mix_tpl)
        loss, tpl_loss, aux_loss = parameterized_objective(
            pred_tpl, conf, cln_tpl, eta=args.eta, tau=args.tau, aux_weight=args.aux_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(estimator.parameters(), 5.0)
        optimizer.step()

        step += 1
        running_loss += float(loss.detach())
        running_tpl += float(tpl_loss.detach())
        running_aux += float(aux_loss.detach())
        count += 1

        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.monotonic() - t0
            print(
                f"step={step}/{args.steps} loss={running_loss/count:.4f} "
                f"tpl={running_tpl/count:.4f} aux={running_aux/count:.4f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            running_loss = running_tpl = running_aux = 0.0
            count = 0

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "architecture": "full_v3",
                "variant": variant_tag,
                "arm": recipe["arch"],
                "eta": args.eta,
                "tau": args.tau,
                "aux_weight": args.aux_weight,
                "seed": args.seed,
                "step": step,
                "smoke": False,
                "model": estimator.state_dict(),
                "optimizer": optimizer.state_dict(),
                "sha256": ev.state_hash(estimator.state_dict()),
            }
            tmp = latest_path.with_suffix(".tmp")
            torch.save(payload, tmp)
            tmp.replace(latest_path)
            if step == args.steps:
                torch.save(payload, final_ckpt)
                meta = {
                    "frontend": str(args.frontend),
                    "eta": args.eta,
                    "tau": args.tau,
                    "aux_weight": args.aux_weight,
                    "steps": step,
                    "seed": args.seed,
                    "params": sum(p.numel() for p in estimator.parameters()),
                    "checkpoint": str(final_ckpt),
                }
                (args.out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(f"[done] Saved final estimator -> {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
