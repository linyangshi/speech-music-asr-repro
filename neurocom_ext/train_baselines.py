"""Fair-comparison Phase-2 Baseline Trainer & Evaluator (+ Wav2Vec 2.0 FC Loss).

Trains and evaluates three critical Neurocomputing comparison baselines under the
EXACT same data (`train-clean-100` + 462 MUSAN train tracks), 12,000-step 3-stage
schedule (6k @ 1e-4 -> 3k @ 3e-5 -> 3k @ 1e-5 + Wav2Vec2 shallow FC loss), and
spectral + 1e-3 * SI-SNR + lambda(u) * FC objective:

  1. `wide_backbone` (~1.33M params): Unconditional parallel mag-phase ResNet
     scaled to match HEMP-Net-SP's 1.332M total parameter budget (channels=112).
  2. `dccrn` (~3.6M params): Deep Complex Convolution Recurrent Network (Hu et al. 2020).
  3. `mpsenet_lite` (~2.0M params): Parallel Magnitude-Phase TF-Conformer restoration
     network following the MP-SENet (Lu et al. 2023) paradigm.

Supports automatic resume (`latest.pt`), single-GPU RTF benchmark, and full WER/SI-SNRi/STOI/PESQ eval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
N_FFT = 1024
HOP = 256


def _ensure_imports() -> None:
    for p in (
        str(REPO_ROOT / "scripts/generic_supplement_20261101"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027/src"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Baseline 1: Equal-Parameter (~1.33M) Wide Unconditional Mag-Phase Backbone
# ---------------------------------------------------------------------------
class _ResBlock2d(nn.Module):
    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class WideMagPhaseBackbone(nn.Module):
    """Same architecture as HEMP-Net's unconditional backbone scaled to ~1.33M params."""

    def __init__(self, channels: int = 112, blocks: int = 6) -> None:
        super().__init__()
        self.inp = nn.Sequential(
            nn.Conv2d(4, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock2d(channels, groups=8) for _ in range(blocks)])
        self.mag_head = nn.Conv2d(channels, 1, 1)
        self.phase_head = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.mag_head.weight)
        nn.init.zeros_(self.mag_head.bias)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, F, T, 2]
        re, im = spec[..., 0], spec[..., 1]
        mag = (re.square() + im.square()).clamp_min(1e-16).sqrt()
        phase = torch.atan2(im, re)
        u = torch.stack(
            [
                torch.log1p(mag),
                mag / (mag.mean((1, 2), keepdim=True) + 1e-8),
                re / mag,
                im / mag,
            ],
            dim=1,
        )
        h = self.blocks(self.inp(u))
        m = 2.0 * torch.sigmoid(self.mag_head(h).squeeze(1))
        dphi = (torch.pi / 2.0) * torch.tanh(self.phase_head(h).squeeze(1))
        est_mag = m * mag
        est_phase = phase + dphi
        return torch.stack([est_mag * torch.cos(est_phase), est_mag * torch.sin(est_phase)], dim=-1)


# ---------------------------------------------------------------------------
# Baseline 2: DCCRN (Deep Complex Convolution Recurrent Network, Hu et al. 2020)
# ---------------------------------------------------------------------------
class ComplexConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size, stride=(2, 1), padding=(1, 1)) -> None:
        super().__init__()
        self.re = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding)
        self.im = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding)

    def forward(self, x_r: torch.Tensor, x_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.re(x_r) - self.im(x_i), self.re(x_i) + self.im(x_r)


class ComplexConvTranspose2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size, stride=(2, 1), padding=(1, 1), output_padding=(0, 0)) -> None:
        super().__init__()
        self.re = nn.ConvTranspose2d(in_c, out_c, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.im = nn.ConvTranspose2d(in_c, out_c, kernel_size, stride=stride, padding=padding, output_padding=output_padding)

    def forward(self, x_r: torch.Tensor, x_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.re(x_r) - self.im(x_i), self.re(x_i) + self.im(x_r)


class DCCRNBaseline(nn.Module):
    """Complex U-Net + LSTM CRM separator (~3.6M params) operating on 513-bin STFT."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        ch = [1, 32, 64, 128, 128, 256]
        self.enc = nn.ModuleList(
            [ComplexConv2d(ch[i], ch[i + 1], kernel_size=(5, 2), stride=(2, 1), padding=(2, 1)) for i in range(5)]
        )
        self.enc_norm_r = nn.ModuleList([nn.GroupNorm(8, c) for c in ch[1:]])
        self.enc_norm_i = nn.ModuleList([nn.GroupNorm(8, c) for c in ch[1:]])
        # After 5 stride-2 freq downsamples on 512 bins -> 16 freq bins * 256 channels
        self.in_proj_r = nn.Linear(256 * 16, hidden)
        self.in_proj_i = nn.Linear(256 * 16, hidden)
        self.lstm_r = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.lstm_i = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.out_proj_r = nn.Linear(hidden * 2, 256 * 16)
        self.out_proj_i = nn.Linear(hidden * 2, 256 * 16)

        dch = [256, 128, 128, 64, 32, 1]
        self.dec = nn.ModuleList(
            [
                ComplexConvTranspose2d(
                    dch[i] * 2, dch[i + 1], kernel_size=(5, 2), stride=(2, 1), padding=(2, 0), output_padding=(1, 0)
                )
                for i in range(5)
            ]
        )
        self.dec_norm_r = nn.ModuleList([nn.GroupNorm(8, c) for c in dch[1:-1]])
        self.dec_norm_i = nn.ModuleList([nn.GroupNorm(8, c) for c in dch[1:-1]])

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, 513, T, 2] -> drop Nyquist bin for clean 512 power-of-2 U-Net, pad back
        b, f_orig, t, _ = spec.shape
        x_r = spec[:, :512, :, 0].unsqueeze(1)
        x_i = spec[:, :512, :, 1].unsqueeze(1)

        skips = []
        for conv, nr, ni in zip(self.enc, self.enc_norm_r, self.enc_norm_i):
            x_r, x_i = conv(x_r, x_i)
            x_r = F.silu(nr(x_r[..., :t]))
            x_i = F.silu(ni(x_i[..., :t]))
            skips.append((x_r, x_i))

        # Bottleneck complex LSTM: [B, C, F, T] -> [B, T, C*F]
        _, c_b, f_b, t_b = x_r.shape
        zr = self.in_proj_r(x_r.permute(0, 3, 1, 2).reshape(b, t_b, c_b * f_b))
        zi = self.in_proj_i(x_i.permute(0, 3, 1, 2).reshape(b, t_b, c_b * f_b))
        rr, _ = self.lstm_r(zr)
        ri, _ = self.lstm_i(zr)
        ir, _ = self.lstm_r(zi)
        ii, _ = self.lstm_i(zi)
        hr = self.out_proj_r(rr - ii).reshape(b, t_b, c_b, f_b).permute(0, 2, 3, 1)
        hi = self.out_proj_i(ri + ir).reshape(b, t_b, c_b, f_b).permute(0, 2, 3, 1)

        for idx, (deconv, (sr, si)) in enumerate(zip(self.dec, reversed(skips))):
            hr = torch.cat([hr, sr], dim=1)
            hi = torch.cat([hi, si], dim=1)
            hr, hi = deconv(hr, hi)
            hr = hr[:, :, : sr.shape[2] * 2, :t]
            hi = hi[:, :, : sr.shape[2] * 2, :t]
            if idx < len(self.dec_norm_r):
                hr = F.silu(self.dec_norm_r[idx](hr))
                hi = F.silu(self.dec_norm_i[idx](hi))

        # Bounded polar CRM (DCCRN-E style)
        m_mag = torch.tanh((hr.square() + hi.square()).clamp_min(1e-16).sqrt()) * 2.0
        m_phase = torch.atan2(hi, hr)
        mr, mi = (m_mag * torch.cos(m_phase)).squeeze(1), (m_mag * torch.sin(m_phase)).squeeze(1)

        in_r, in_i = spec[:, :512, :, 0], spec[:, :512, :, 1]
        out_r = in_r * mr - in_i * mi
        out_i = in_r * mi + in_i * mr
        # Preserve Nyquist bin unmodified
        out_r = torch.cat([out_r, spec[:, 512:, :, 0]], dim=1)
        out_i = torch.cat([out_i, spec[:, 512:, :, 1]], dim=1)
        return torch.stack([out_r, out_i], dim=-1)


# ---------------------------------------------------------------------------
# Baseline 3: MP-SENet-Lite (Parallel Mag-Phase TF-Conformer, Lu et al. 2023)
# ---------------------------------------------------------------------------
class _TFTransformerBlock(nn.Module):
    """Alternating Time-axis and Frequency-axis Multi-Head Self-Attention + FFN."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.t_norm = nn.LayerNorm(dim)
        self.t_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.t_ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.f_norm = nn.LayerNorm(dim)
        self.f_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.f_ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T]
        b, c, f, t = x.shape
        # Time attention
        xt = x.permute(0, 2, 3, 1).reshape(b * f, t, c)
        nt = self.t_norm(xt)
        xt = xt + self.t_attn(nt, nt, nt, need_weights=False)[0]
        xt = xt + self.t_ffn(xt)
        # Frequency attention
        xf = xt.reshape(b, f, t, c).permute(0, 2, 1, 3).reshape(b * t, f, c)
        nf = self.f_norm(xf)
        xf = xf + self.f_attn(nf, nf, nf, need_weights=False)[0]
        xf = xf + self.f_ffn(xf)
        return xf.reshape(b, t, f, c).permute(0, 3, 2, 1)


class MPSENetLiteBaseline(nn.Module):
    """Parallel magnitude-phase encoder/decoder with TF-Attention bottleneck (~1.8M params)."""

    def __init__(self, dim: int = 64, num_blocks: int = 4) -> None:
        super().__init__()
        # Downsample frequency 513 -> 65 via 3 stride-2 freq convs
        self.enc = nn.Sequential(
            nn.Conv2d(3, dim // 2, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim // 2),
            nn.SiLU(),
            nn.Conv2d(dim // 2, dim, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
        )
        self.tf_blocks = nn.Sequential(*[_TFTransformerBlock(dim, heads=4) for _ in range(num_blocks)])
        self.mag_dec = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
            nn.ConvTranspose2d(dim, dim // 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim // 2),
            nn.SiLU(),
            nn.ConvTranspose2d(dim // 2, 1, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
        )
        self.phase_dec = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim),
            nn.SiLU(),
            nn.ConvTranspose2d(dim, dim // 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
            nn.GroupNorm(8, dim // 2),
            nn.SiLU(),
            nn.ConvTranspose2d(dim // 2, 2, kernel_size=(4, 3), stride=(2, 1), padding=(1, 1)),
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        b, f_orig, t, _ = spec.shape
        re, im = spec[..., 0], spec[..., 1]
        mag = (re.square() + im.square()).clamp_min(1e-16).sqrt()
        inp = torch.stack([torch.log1p(mag), re / mag, im / mag], dim=1)
        h = self.tf_blocks(self.enc(inp))

        m_logit = self.mag_dec(h)
        m_logit = F.interpolate(m_logit, size=(f_orig, t), mode="bilinear", align_corners=False).squeeze(1)
        est_mag = 2.0 * torch.sigmoid(m_logit) * mag

        p_raw = self.phase_dec(h)
        p_raw = F.interpolate(p_raw, size=(f_orig, t), mode="bilinear", align_corners=False)
        est_phase = torch.atan2(p_raw[:, 1], p_raw[:, 0])
        return torch.stack([est_mag * torch.cos(est_phase), est_mag * torch.sin(est_phase)], dim=-1)


def build_baseline(arch: str) -> nn.Module:
    if arch == "wide_backbone":
        return WideMagPhaseBackbone(channels=112, blocks=6)
    if arch == "dccrn":
        return DCCRNBaseline(hidden=256)
    if arch == "mpsenet_lite":
        return MPSENetLiteBaseline(dim=64, num_blocks=4)
    raise ValueError(f"Unknown baseline arch: {arch}")


def spectral_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_mag = pred.square().sum(-1).clamp_min(1e-16).sqrt()
    tgt_mag = target.square().sum(-1).clamp_min(1e-16).sqrt()
    return F.l1_loss(pred, target) + F.l1_loss(pred_mag, tgt_mag)


def neg_si_snr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = pred - pred.mean(dim=-1, keepdim=True)
    t = target - target.mean(dim=-1, keepdim=True)
    t_energy = t.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps)
    proj = (p * t).sum(dim=-1, keepdim=True) / t_energy * t
    noise = p - proj
    snr = 10.0 * torch.log10(proj.pow(2).sum(dim=-1).clamp_min(eps) / noise.pow(2).sum(dim=-1).clamp_min(eps))
    return -snr.mean()


def evaluate_baseline(
    model: nn.Module,
    arch: str,
    manifest_path: Path,
    out_dir: Path,
    device: torch.device,
    base_runtime,
    backend_name: str = "wav2vec2_base",
) -> None:
    from neurocom_ext.eval_suite import (
        ASRBackend,
        aggregate_rows,
        compute_quality_metrics,
        mix_item,
        normalize_text,
        si_snr_db,
        word_alignment,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        print(f"[skip] Eval already complete: {summary_path}")
        return

    model.eval().to(device)
    asr = ASRBackend(backend_name, device=device)
    items = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []

    with torch.inference_mode():
        for item in tqdm(items, desc=f"eval {arch}", mininterval=10.0, miniters=20):
            ref_text = normalize_text(item["text"])
            if not ref_text:
                continue
            mixture, clean = mix_item(item)
            wave = mixture.to(device)
            spec = base_runtime.legacy.complex_stft(wave, n_fft=N_FFT, hop_length=HOP).unsqueeze(0)
            pred_spec = model(spec)[0]
            enh = base_runtime.legacy.complex_istft(pred_spec, length=wave.numel(), n_fft=N_FFT, hop_length=HOP)
            hyp_text = asr.transcribe(enh)
            align = word_alignment(ref_text, hyp_text)
            enh_cpu = enh.detach().cpu()
            snri = si_snr_db(enh_cpu, clean) - si_snr_db(mixture, clean)
            stoi_val, pesq_val = compute_quality_metrics(enh_cpu.numpy(), clean.numpy(), True, True)
            rows.append({
                "id": item["id"],
                "snr_db": float(item["snr_db"]),
                "music_audio": item.get("music_audio", ""),
                "ref": ref_text,
                "hyp": hyp_text,
                **align,
                "si_snri": snri,
                "stoi": stoi_val,
                "pesq": pesq_val,
            })

    # Benchmark RTF on 10s input
    dummy = torch.randn(RATE * 10, device=device)
    with torch.inference_mode():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(5):
            s = base_runtime.legacy.complex_stft(dummy, n_fft=N_FFT, hop_length=HOP).unsqueeze(0)
            _ = base_runtime.legacy.complex_istft(model(s)[0], length=dummy.numel(), n_fft=N_FFT, hop_length=HOP)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            s = base_runtime.legacy.complex_stft(dummy, n_fft=N_FFT, hop_length=HOP).unsqueeze(0)
            _ = base_runtime.legacy.complex_istft(model(s)[0], length=dummy.numel(), n_fft=N_FFT, hop_length=HOP)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rtf = ((time.perf_counter() - t0) / 20.0) / 10.0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

    summary = {
        "frontend_kind": arch,
        "backend": backend_name,
        "manifest": str(manifest_path),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 4),
        "rtf": round(rtf, 6),
        "peak_vram_mib": round(peak_mib, 2),
        **aggregate_rows(rows),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval done] {arch}: WER={summary['overall']['wer_pct']:.3f}%, Params={summary['params_m']}M, RTF={summary['rtf']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("wide_backbone", "dccrn", "mpsenet_lite"), required=True)
    parser.add_argument("--speech-dir", type=Path, required=True)
    parser.add_argument("--musan-music-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path)
    parser.add_argument("--steps", type=int, default=12_000)
    parser.add_argument("--fc-start-step", type=int, default=9_000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--micro-batch", type=int, default=4, help="Micro-batch size for grad accumulation (keeps VRAM <10GB with FC loss).")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    _ensure_imports()
    import generic_evaluate as ev
    from neurocom_ext.build_manifests import scan_interference, scan_librispeech
    from neurocom_ext.fc_loss import Wav2Vec2ShallowFCLoss, fc_weight_at
    from neurocom_ext.train_ablations import SpeechMusicMixDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = ev.runtime(REPO_ROOT / "scripts/generic_frozen_20261027")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = build_baseline(args.arch).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {args.arch}: {params_m:.4f}M params")

    final_ckpt = args.out_dir / f"checkpoint_step{args.steps}.pt"
    latest_ckpt = args.out_dir / "latest.pt"

    if args.eval_only or final_ckpt.exists():
        ckpt = torch.load(final_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[loaded] {final_ckpt}")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        start_step = 0
        if latest_ckpt.exists():
            state = torch.load(latest_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            print(f"[resume] {args.arch} from step {start_step} -> {args.steps}")

        fc_criterion = Wav2Vec2ShallowFCLoss(num_layers=3, device=device)
        speech_files = [Path(r["speech_audio"]) for r in scan_librispeech(args.speech_dir)]
        music_files = scan_interference(args.musan_music_dir, "musan_music_test", musan_split="train")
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

        model.train()
        t0 = time.monotonic()
        step = start_step
        acc_loss, acc_spec, acc_fc, cnt = 0.0, 0.0, 0.0, 0

        for mixed, clean in loader:
            if step >= args.steps:
                break
            # Exact 3-stage LR schedule matching HEMP-Net: 0..6k=1e-4, 6k..9k=3e-5, 9k..12k=1e-5
            if step == 6000:
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
            elif step == args.fc_start_step:
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)

            mixed = mixed.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            fc_w = (
                fc_weight_at(step - args.fc_start_step, target_weight=0.02, ramp_steps=500)
                if step >= args.fc_start_step
                else 0.0
            )

            optimizer.zero_grad(set_to_none=True)
            mb = max(1, min(args.micro_batch, args.batch_size))
            n_chunks = (mixed.shape[0] + mb - 1) // mb
            step_loss_val, step_spec_val, step_fc_val = 0.0, 0.0, 0.0

            for ci in range(n_chunks):
                s_idx, e_idx = ci * mb, min(mixed.shape[0], (ci + 1) * mb)
                m_sub, c_sub = mixed[s_idx:e_idx], clean[s_idx:e_idx]
                mix_spec = torch.stack([base.legacy.complex_stft(w, n_fft=N_FFT, hop_length=HOP) for w in m_sub])
                cln_spec = torch.stack([base.legacy.complex_stft(w, n_fft=N_FFT, hop_length=HOP) for w in c_sub])
                pred_spec = model(mix_spec)
                pred_wave = torch.stack(
                    [base.legacy.complex_istft(s, length=m_sub.shape[-1], n_fft=N_FFT, hop_length=HOP) for s in pred_spec]
                )
                l_spec = spectral_loss(pred_spec, cln_spec)
                l_sisnr = neg_si_snr_loss(pred_wave, c_sub)
                l_fc = fc_criterion(pred_wave, c_sub) if fc_w > 0.0 else l_spec.new_zeros(())
                loss_chunk = (l_spec + 1e-3 * l_sisnr + fc_w * l_fc) / n_chunks
                loss_chunk.backward()
                step_loss_val += float(loss_chunk.detach())
                step_spec_val += float(l_spec.detach()) / n_chunks
                step_fc_val += float(l_fc.detach()) / n_chunks
                del mix_spec, cln_spec, pred_spec, pred_wave, l_spec, l_sisnr, l_fc, loss_chunk

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            acc_loss += step_loss_val
            acc_spec += step_spec_val
            acc_fc += step_fc_val
            cnt += 1

            if step % 500 == 0 or step == args.steps:
                print(
                    f"[{args.arch}] step={step}/{args.steps} loss={acc_loss/cnt:.4f} "
                    f"spec={acc_spec/cnt:.4f} fc={acc_fc/cnt:.4f} elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )
                acc_loss = acc_spec = acc_fc = 0.0
                cnt = 0

            if step % args.save_every == 0 or step == args.steps:
                payload = {
                    "arch": args.arch,
                    "step": step,
                    "seed": args.seed,
                    "params_m": round(params_m, 4),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                tmp = latest_ckpt.with_suffix(".tmp")
                torch.save(payload, tmp)
                tmp.replace(latest_ckpt)
                if step == args.steps:
                    torch.save(payload, final_ckpt)
                    print(f"[done] Saved {final_ckpt}", flush=True)

    if args.eval_manifest:
        evaluate_baseline(model, args.arch, args.eval_manifest, args.out_dir / "eval_test_clean", device, base)


if __name__ == "__main__":
    main()
