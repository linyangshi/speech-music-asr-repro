"""Unified Neurocomputing Phase-1 evaluation & single-GPU benchmark suite.

Zero-training evaluation for:
  Frontends: clean, mixed, hemp_net, hemp_net_sp (sym/asym), hdemucs, htdemucs (+ optional OA betas)
  Backends:  wav2vec2_base, wav2vec2_large, hubert_large, whisper_base, whisper_small
  Metrics:   Corpus WER (overall + per-SNR, S/D/I), SI-SNRi (dB), STOI, WB-PESQ
  Benchmark: Unified single-GPU Params (M), RTF (10s @ 16kHz, batch=1), Peak VRAM (MiB)

Optimizations for Colab stability & speed:
  - Instant skip if `summary.json` already covers all utterances (no model load).
  - Single-pass multi-OA evaluation (`--oa-betas 0.0,0.2`) cuts HDemucs/HTDemucs time in half.
  - Background CPU thread pool overlaps `PESQ / STOI` with GPU inference.
  - Throttled tqdm (`mininterval=10s`) & batched Drive flushes prevent VS Code/Colab disconnects.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torchaudio
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
COUNTS = ("errors", "words", "substitutions", "deletions", "insertions")


def _ensure_repo_imports() -> None:
    paths = [
        str(REPO_ROOT / "scripts/generic_supplement_20261101"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027"),
        str(REPO_ROOT / "scripts/generic_frozen_20261027/src"),
        str(REPO_ROOT / "experiments/revision_source_r1"),
    ]
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)


def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^A-Z ]+", " ", str(text).upper()).split())


def word_alignment(reference: str, hypothesis: str) -> dict[str, int]:
    ref, hyp = reference.split(), hypothesis.split()
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, word in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, predicted in enumerate(hyp, 1):
            cost, s, d, ins = previous[j - 1]
            diff = int(word != predicted)
            choices = [(cost + diff, s + diff, d, ins)]
            cost, s, d, ins = previous[j]
            choices.append((cost + 1, s, d + 1, ins))
            cost, s, d, ins = current[-1]
            choices.append((cost + 1, s, d, ins + 1))
            current.append(min(choices))
        previous = current
    errors, s, d, ins = previous[-1]
    return {"errors": errors, "words": len(ref), "substitutions": s, "deletions": d, "insertions": ins}


def si_snr_db(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    est = estimate.double() - estimate.double().mean()
    tgt = target.double() - target.double().mean()
    tgt_energy = tgt.pow(2).sum().clamp_min(eps)
    proj = torch.dot(est, tgt) / tgt_energy * tgt
    noise = est - proj
    val = 10.0 * torch.log10(proj.pow(2).sum().clamp_min(eps) / noise.pow(2).sum().clamp_min(eps))
    return float(val.item())


def load_audio_16k(path: str | Path) -> torch.Tensor:
    """Load any audio file (wav/flac/mp3/ogg) as 1D float32 tensor at 16 kHz mono."""
    p = str(path)
    try:
        wave, sr = torchaudio.load(p)
    except Exception:
        import soundfile as sf

        data, sr = sf.read(p, dtype="float32", always_2d=True)
        wave = torch.from_numpy(data.T)
    if wave.shape[0] > 1:
        wave = wave.mean(dim=0, keepdim=True)
    if sr != RATE:
        wave = torchaudio.functional.resample(wave, sr, RATE)
    return wave.squeeze(0).contiguous().to(torch.float32)


def mix_item(item: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(mixture, clean)` 1D 16 kHz tensors matching the paper's SNR formula."""
    speech = load_audio_16k(item["speech_audio"])
    if item.get("clean") or not item.get("music_audio"):
        return speech.clone(), speech

    noise = load_audio_16k(item["music_audio"])
    target_len = speech.numel()
    if noise.numel() > target_len:
        max_start = noise.numel() - target_len
        offset_seed = int(item.get("music_offset_seed", 0))
        start = offset_seed % (max_start + 1) if max_start > 0 else 0
        aligned = noise[start : start + target_len]
    elif noise.numel() < target_len:
        reps = (target_len + noise.numel() - 1) // noise.numel()
        aligned = noise.repeat(reps)[:target_len]
    else:
        aligned = noise

    snr_db = float(item["snr_db"])
    e_s = speech.pow(2).sum().clamp_min(1e-12)
    e_n = aligned.pow(2).sum().clamp_min(1e-12)
    scale = torch.sqrt(e_s / ((10.0 ** (snr_db / 10.0)) * e_n))
    mixture = speech + aligned * scale
    return mixture, speech


def _feature_pair(energy: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spatial = torch.einsum("bpt,pf->bft", energy, mask)
    spatial = spatial / mask.sum(0).clamp_min(1.0)[None, :, None]
    spatial = spatial / (spatial.mean((1, 2), keepdim=True) + 1e-8)
    return energy, torch.log1p(spatial).unsqueeze(1)


class FrontendRunner:
    """Unified wrapper around all supported frontends + optional Observation Adding."""

    def __init__(
        self,
        kind: str,
        device: torch.device,
        frontend_ckpt: Path | None = None,
        estimator_ckpt: Path | None = None,
        htdemucs_name: str = "htdemucs",
        oa_beta: float = 0.0,
    ) -> None:
        self.kind = kind
        self.device = device
        self.oa_beta = float(oa_beta)
        self.params = 0
        self.n_fft = 1024
        self.hop = 256
        self._base = None
        self.model = None
        self.estimator = None
        self.mask = None
        self.demucs_sr = 44100
        self.vocals_idx = 3

        if kind in ("hemp_net", "hemp_net_sp"):
            if frontend_ckpt is None:
                raise ValueError(f"--frontend is required for {kind}")
            _ensure_repo_imports()
            import generic_evaluate as ev

            self._base = ev.runtime(REPO_ROOT / "scripts/generic_frozen_20261027")
            saved = torch.load(frontend_ckpt, map_location="cpu", weights_only=True)
            recipe = saved["args"]
            self.n_fft = int(recipe.get("n_fft", 1024))
            self.hop = int(recipe.get("hop_length", 256))
            self.model = self._base.factory(
                recipe["arch"],
                recipe["channels"],
                recipe["blocks"],
                sample_rate=RATE,
                n_fft=self.n_fft,
            )
            self.model.load_state_dict(saved["model"], strict=True)
            self.model.eval().to(device)
            self.params = sum(p.numel() for p in self.model.parameters())

            if kind == "hemp_net_sp":
                if estimator_ckpt is None:
                    raise ValueError("--estimator is required for hemp_net_sp")
                from generic_condition_estimator_v3 import FullEstimator

                ckpt = torch.load(estimator_ckpt, map_location="cpu", weights_only=True)
                self.mask = self.model.pitch_mask
                self.estimator = FullEstimator(ckpt["variant"], self.mask.detach().cpu())
                self.estimator.load_state_dict(ckpt["model"], strict=True)
                self.estimator.eval().to(device)
                self.params += sum(p.numel() for p in self.estimator.parameters())

        elif kind == "hdemucs":
            bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
            self.model = bundle.get_model().eval().to(device)
            self.demucs_sr = int(bundle.sample_rate)
            self.vocals_idx = list(self.model.sources).index("vocals")
            self.params = sum(p.numel() for p in self.model.parameters())

        elif kind == "htdemucs":
            from demucs.pretrained import get_model

            self.model = get_model(htdemucs_name).eval().to(device)
            self.demucs_sr = int(self.model.samplerate)
            self.vocals_idx = list(self.model.sources).index("vocals")
            self.params = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def enhance_raw(self, mixture: torch.Tensor, clean: torch.Tensor | None = None) -> torch.Tensor:
        """Run the frontend once without OA blending."""
        if self.kind == "clean":
            if clean is None:
                raise ValueError("clean waveform required for kind='clean'")
            return clean.to(self.device)
        if self.kind == "mixed":
            return mixture.to(self.device)

        wave = mixture.to(self.device)
        if self.kind in ("hemp_net", "hemp_net_sp"):
            spec = self._base.legacy.complex_stft(wave, n_fft=self.n_fft, hop_length=self.hop).unsqueeze(0)
            if self.estimator is None:
                predicted = self.model(spec).separated_spec[0]
            else:
                magnitude = spec.square().sum(-1).clamp_min(1e-16).sqrt()
                energy, _ = self.estimator(magnitude, self.model.harmonic_features(magnitude)[0])
                pair = _feature_pair(energy, self.mask.to(self.device))
                with patch.object(self.model, "harmonic_features", return_value=pair):
                    predicted = self.model(spec).separated_spec[0]
            out = self._base.legacy.complex_istft(
                predicted, length=wave.numel(), n_fft=self.n_fft, hop_length=self.hop
            )
        elif self.kind == "hdemucs":
            up = torchaudio.functional.resample(wave.unsqueeze(0), RATE, self.demucs_sr)
            stereo = up.repeat(2, 1).unsqueeze(0)
            ref = stereo.mean(dim=1, keepdim=True)
            std = ref.std(dim=-1, keepdim=True).clamp_min(1e-8)
            norm = (stereo - ref.mean(dim=-1, keepdim=True)) / std
            sources = self.model(norm) * std + ref.mean(dim=-1, keepdim=True)
            vocals = sources[0, self.vocals_idx].mean(dim=0, keepdim=True)
            out = torchaudio.functional.resample(vocals, self.demucs_sr, RATE).squeeze(0)
            out = out[: wave.numel()] if out.numel() >= wave.numel() else torch.nn.functional.pad(
                out, (0, wave.numel() - out.numel())
            )
        elif self.kind == "htdemucs":
            from demucs.apply import apply_model

            up = torchaudio.functional.resample(wave.unsqueeze(0), RATE, self.demucs_sr)
            stereo = up.repeat(2, 1).unsqueeze(0)
            sources = apply_model(
                self.model, stereo, device=self.device, shifts=0, progress=False, split=True
            )
            vocals = sources[0, self.vocals_idx].mean(dim=0, keepdim=True)
            out = torchaudio.functional.resample(vocals, self.demucs_sr, RATE).squeeze(0)
            out = out[: wave.numel()] if out.numel() >= wave.numel() else torch.nn.functional.pad(
                out, (0, wave.numel() - out.numel())
            )
        else:
            raise ValueError(f"Unsupported frontend: {self.kind}")
        return out

    @torch.inference_mode()
    def enhance(self, mixture: torch.Tensor, clean: torch.Tensor | None = None) -> torch.Tensor:
        out = self.enhance_raw(mixture, clean=clean)
        if self.oa_beta > 0.0 and self.kind not in ("clean", "mixed"):
            out = (1.0 - self.oa_beta) * out + self.oa_beta * mixture.to(self.device)
        return out


class ASRBackend:
    """Unified ASR decoder for Wav2Vec 2.0, HuBERT, and Whisper."""

    CTC_BUNDLES = {
        "wav2vec2_base": "WAV2VEC2_ASR_BASE_960H",
        "wav2vec2_large": "WAV2VEC2_ASR_LARGE_960H",
        "hubert_large": "HUBERT_ASR_LARGE",
    }

    def __init__(self, name: str, device: torch.device) -> None:
        self.name = name
        self.device = device
        if name in self.CTC_BUNDLES:
            bundle = getattr(torchaudio.pipelines, self.CTC_BUNDLES[name])
            self.model = bundle.get_model().eval().to(device)
            self.labels = bundle.get_labels()
            self.is_whisper = False
        elif name.startswith("whisper_"):
            import whisper

            size = name.split("_", 1)[1]
            self.model = whisper.load_model(size, device=str(device))
            self.is_whisper = True
        else:
            raise ValueError(f"Unknown backend: {name}")

    @torch.inference_mode()
    def transcribe(self, wave_16k: torch.Tensor) -> str:
        if not self.is_whisper:
            emissions, _ = self.model(wave_16k.unsqueeze(0).to(self.device))
            indices = torch.argmax(emissions[0], dim=-1)
            indices = torch.unique_consecutive(indices, dim=-1).tolist()
            tokens = [self.labels[i] for i in indices if i != 0]
            return normalize_text("".join(tokens).replace("|", " "))
        audio_np = wave_16k.detach().cpu().numpy().astype(np.float32)
        result = self.model.transcribe(audio_np, language="en", fp16=(self.device.type == "cuda"))
        return normalize_text(result.get("text", ""))


def compute_quality_metrics(
    enhanced: np.ndarray,
    clean: np.ndarray,
    enable_pesq: bool,
    enable_stoi: bool,
) -> tuple[float | None, float | None]:
    stoi_val, pesq_val = None, None
    n = min(len(enhanced), len(clean))
    est, ref = enhanced[:n].astype(np.float64), clean[:n].astype(np.float64)
    if enable_stoi:
        try:
            from pystoi import stoi

            val = float(stoi(ref, est, RATE, extended=False))
            if math.isfinite(val):
                stoi_val = val
        except Exception:
            stoi_val = None
    if enable_pesq:
        try:
            from pesq import pesq

            val = float(pesq(RATE, ref.astype(np.float32), est.astype(np.float32), "wb"))
            if math.isfinite(val):
                pesq_val = val
        except Exception:
            pesq_val = None
    return stoi_val, pesq_val


def aggregate_rows(rows: list[dict]) -> dict:
    def _collect(group: list[dict]) -> dict:
        totals = {k: sum(int(r[k]) for r in group) for k in COUNTS}
        wer_pct = 100.0 * totals["errors"] / max(1, totals["words"])
        out = {**totals, "num_items": len(group), "wer_pct": wer_pct}
        for field in ("si_snri", "stoi", "pesq"):
            vals = [float(r[field]) for r in group if r.get(field) is not None and math.isfinite(r[field])]
            out[field] = (sum(vals) / len(vals)) if vals else None
        return out

    by_snr: dict[str, list[dict]] = {}
    for r in rows:
        key = "clean" if r["snr_db"] is None else format(float(r["snr_db"]), "g")
        by_snr.setdefault(key, []).append(r)
    return {
        "overall": _collect(rows),
        "by_snr": {k: _collect(v) for k, v in sorted(by_snr.items())},
    }


def run_benchmark(runner: FrontendRunner, seconds: float = 10.0, warmup: int = 5, repeats: int = 20) -> dict:
    wave = torch.randn(int(RATE * seconds), device=runner.device, dtype=torch.float32)
    if runner.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(runner.device)
    for _ in range(warmup):
        _ = runner.enhance(wave, clean=wave)
    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
        torch.cuda.reset_peak_memory_stats(runner.device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = runner.enhance(wave, clean=wave)
    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
    elapsed = (time.perf_counter() - t0) / repeats
    peak_mib = (
        torch.cuda.max_memory_allocated(runner.device) / (1024**2) if runner.device.type == "cuda" else 0.0
    )
    gpu_name = torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else "CPU"
    return {
        "frontend": runner.kind,
        "oa_beta": runner.oa_beta,
        "params_m": round(runner.params / 1e6, 4),
        "input_seconds": seconds,
        "mean_infer_seconds": round(elapsed, 6),
        "rtf": round(elapsed / seconds, 6),
        "peak_vram_mib": round(peak_mib, 2),
        "device_name": gpu_name,
    }


def _beta_out_dir(base_dir: Path, beta: float, single_mode: bool) -> Path:
    if single_mode or abs(beta) < 1e-9:
        return base_dir
    tag = f"oa{int(round(beta * 10)):02d}"
    return base_dir.parent / f"{base_dir.name}_{tag}"


def _summary_complete(out_dir: Path, expected_items: int) -> bool:
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return int(data.get("overall", {}).get("num_items", 0)) >= expected_items
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frontend-kind",
        choices=("clean", "mixed", "hemp_net", "hemp_net_sp", "hdemucs", "htdemucs"),
        required=True,
    )
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--estimator", type=Path)
    parser.add_argument("--htdemucs-name", default="htdemucs")
    parser.add_argument("--oa-beta", type=float, default=0.0)
    parser.add_argument(
        "--oa-betas",
        default="",
        help="Comma-separated OA betas evaluated in a SINGLE frontend forward pass (e.g. '0.0,0.2').",
    )
    parser.add_argument(
        "--backend",
        choices=("wav2vec2_base", "wav2vec2_large", "hubert_large", "whisper_base", "whisper_small"),
        default="wav2vec2_base",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-pesq", action="store_true")
    parser.add_argument("--no-stoi", action="store_true")
    parser.add_argument("--flush-every", type=int, default=20, help="Flush Drive JSONL every N utterances.")
    parser.add_argument("--tqdm-interval", type=float, default=10.0, help="Seconds between progress updates.")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.benchmark:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        runner = FrontendRunner(
            kind=args.frontend_kind,
            device=device,
            frontend_ckpt=args.frontend,
            estimator_ckpt=args.estimator,
            htdemucs_name=args.htdemucs_name,
            oa_beta=args.oa_beta,
        )
        bench = run_benchmark(runner)
        (args.out_dir / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(json.dumps(bench, indent=2))
        return

    if args.manifest is None:
        parser.error("--manifest is required unless --benchmark is set")

    items = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    valid_items = [it for it in items if normalize_text(it["text"])]

    if args.oa_betas.strip():
        betas = [float(x) for x in args.oa_betas.split(",") if x.strip()]
        single_mode = False
    else:
        betas = [float(args.oa_beta)]
        single_mode = True

    targets: list[tuple[float, Path]] = [(b, _beta_out_dir(args.out_dir, b, single_mode)) for b in betas]
    if all(_summary_complete(d, len(valid_items)) for _, d in targets):
        for b, d in targets:
            data = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            print(f"[skip] {d.name} already complete (WER={data['overall']['wer_pct']:.3f}%)")
        return

    # Load existing partial rows per beta target
    done_by_beta: dict[float, dict[str, dict]] = {}
    for b, d in targets:
        d.mkdir(parents=True, exist_ok=True)
        utt_path = d / "utterances.jsonl"
        done: dict[str, dict] = {}
        if utt_path.exists():
            for line in utt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                        done[row["id"]] = row
                    except Exception:
                        continue
        done_by_beta[b] = done

    runner = FrontendRunner(
        kind=args.frontend_kind,
        device=device,
        frontend_ckpt=args.frontend,
        estimator_ckpt=args.estimator,
        htdemucs_name=args.htdemucs_name,
        oa_beta=0.0,
    )
    asr = ASRBackend(args.backend, device=device)

    enable_pesq = not args.no_pesq
    enable_stoi = not args.no_stoi
    handles = {b: (d / "utterances.jsonl").open("a", encoding="utf-8") for b, d in targets}
    pending_writes = {b: 0 for b, _ in targets}
    pending_futures: list[tuple[float, dict, Future]] = []

    def _drain_futures(force_all: bool = False) -> None:
        nonlocal pending_futures
        still: list[tuple[float, dict, Future]] = []
        for b, row_base, fut in pending_futures:
            if force_all or fut.done():
                stoi_val, pesq_val = fut.result()
                row_base["stoi"] = stoi_val
                row_base["pesq"] = pesq_val
                handles[b].write(json.dumps(row_base, ensure_ascii=False) + "\n")
                done_by_beta[b][row_base["id"]] = row_base
                pending_writes[b] += 1
                if pending_writes[b] >= args.flush_every:
                    handles[b].flush()
                    pending_writes[b] = 0
            else:
                still.append((b, row_base, fut))
        pending_futures = still

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pbar = tqdm(
                valid_items,
                desc=f"{args.frontend_kind} | {args.backend}",
                mininterval=args.tqdm_interval,
                miniters=10,
            )
            for item in pbar:
                needed_betas = [b for b, _ in targets if item["id"] not in done_by_beta[b]]
                if not needed_betas:
                    continue

                ref_text = normalize_text(item["text"])
                mixture, clean = mix_item(item)
                raw_enhanced = runner.enhance_raw(mixture, clean=clean)
                mix_dev = mixture.to(device)
                is_clean = bool(item.get("clean")) or not item.get("music_audio")
                mix_si_snr = None if is_clean else si_snr_db(mixture, clean)
                clean_np = clean.numpy()

                for b in needed_betas:
                    if b > 0.0 and args.frontend_kind not in ("clean", "mixed"):
                        enh = (1.0 - b) * raw_enhanced + b * mix_dev
                    else:
                        enh = raw_enhanced
                    hyp_text = asr.transcribe(enh)
                    align = word_alignment(ref_text, hyp_text)
                    enh_cpu = enh.detach().cpu()
                    snri = None if is_clean else (si_snr_db(enh_cpu, clean) - mix_si_snr)
                    row_base = {
                        "id": item["id"],
                        "snr_db": None if is_clean else float(item["snr_db"]),
                        "music_audio": item.get("music_audio", ""),
                        "ref": ref_text,
                        "hyp": hyp_text,
                        **align,
                        "si_snri": snri,
                        "stoi": None,
                        "pesq": None,
                    }
                    if enable_pesq or enable_stoi:
                        fut = pool.submit(
                            compute_quality_metrics,
                            enh_cpu.numpy(),
                            clean_np,
                            enable_pesq,
                            enable_stoi,
                        )
                        pending_futures.append((b, row_base, fut))
                    else:
                        handles[b].write(json.dumps(row_base, ensure_ascii=False) + "\n")
                        done_by_beta[b][row_base["id"]] = row_base
                        pending_writes[b] += 1
                        if pending_writes[b] >= args.flush_every:
                            handles[b].flush()
                            pending_writes[b] = 0

                # Backpressure so CPU queue doesn't grow unbounded
                if len(pending_futures) >= 8:
                    _drain_futures(force_all=False)

            _drain_futures(force_all=True)
    finally:
        for b, fh in handles.items():
            fh.flush()
            fh.close()

    for b, d in targets:
        ordered = [done_by_beta[b][it["id"]] for it in valid_items if it["id"] in done_by_beta[b]]
        summary = {
            "frontend_kind": args.frontend_kind,
            "frontend_ckpt": str(args.frontend) if args.frontend else None,
            "estimator_ckpt": str(args.estimator) if args.estimator else None,
            "oa_beta": b,
            "backend": args.backend,
            "manifest": str(args.manifest),
            "params_m": round(runner.params / 1e6, 4),
            **aggregate_rows(ordered),
        }
        (d / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[done] {d.name}: WER={summary['overall']['wer_pct']:.3f}%, SI-SNRi={summary['overall']['si_snri']}, STOI={summary['overall']['stoi']}, PESQ={summary['overall']['pesq']}")

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
