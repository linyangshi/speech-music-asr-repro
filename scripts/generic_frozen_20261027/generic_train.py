"""Isolated, provenance-recorded training; signal path matches the legacy runner."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torchaudio

import generic_units_legacy as legacy

LEGACY_FACTORY = legacy.build_unit


def factory(arch, channels, blocks, *, sample_rate=16000, n_fft=1024):
    if arch == "phase_ordinary_context_lite":
        from generic_context_controls import build_control
        return build_control(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)
    return LEGACY_FACTORY(arch, channels, blocks, sample_rate=sample_rate, n_fft=n_fft)


legacy.build_unit = factory


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def object_hash(value):
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(state_hash({"tensor": item}).encode())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                digest.update(repr(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def configure(seed, strict):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(strict)


def provenance(args):
    root = Path(__file__).resolve().parent
    sources = sorted(root.glob("*.py")) + sorted((root / "src").rglob("*.py"))
    info = {
        "args": vars(args), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": os.sys.version, "hostname": os.uname().nodename,
        "numpy": str(np.__version__), "torchaudio": str(torchaudio.__version__),
        "strict_determinism": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "manifest_sha256": sha_file(args.manifest),
        "sources": {str(p.relative_to(root)): sha_file(p) for p in sources},
        "init_checkpoint_sha256": sha_file(args.init_checkpoint) if args.init_checkpoint else None,
    }
    info["source_bundle_sha256"] = hashlib.sha256(json.dumps(info["sources"], sort_keys=True).encode()).hexdigest()
    if args.device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def train(args):
    configure(args.seed, not args.allow_nondeterministic)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.pt").exists() or (out / "loss_history.jsonl").exists():
        raise RuntimeError("Existing run must not be overwritten; choose a fresh run directory")
    device = torch.device(args.device)
    items = legacy.read_jsonl(args.manifest)
    model = factory(args.arch, args.channels, args.blocks, sample_rate=args.sample_rate, n_fft=args.n_fft).to(device)
    legacy.load_partial_init(model, args.init_checkpoint, out)
    if args.init_checkpoint:
        init = json.loads((out / "init_report.json").read_text())
        permitted = ("pitch_proj.", "harmonic_gain.", "harmonic_bias.", "preserve_head.", "residual_head.")
        if args.arch.startswith("phase_relation_"):
            permitted += ("harmonic_relation.",)
        if init["unexpected_keys"] or any(not key.startswith(permitted) for key in init["missing_keys"]):
            raise RuntimeError(f"Unexpected warm-start mismatch: {init}")
        if args.arch.startswith("phase_relation_"):
            expected = {"pitch_proj.0.weight", "pitch_proj.0.bias", "pitch_proj.1.weight", "pitch_proj.1.bias",
                        "harmonic_gain.weight", "harmonic_gain.bias", "harmonic_bias.weight", "harmonic_bias.bias",
                        "harmonic_relation.0.weight", "harmonic_relation.0.bias",
                        "harmonic_relation.2.weight", "harmonic_relation.2.bias"}
            if set(init["missing_keys"]) != expected:
                raise RuntimeError("Relation warm-start must lack exactly the12 declared new-context tensors")
        if args.arch.startswith("phase_coincidence_"):
            expected = {"pitch_proj.0.weight", "pitch_proj.0.bias", "pitch_proj.1.weight", "pitch_proj.1.bias",
                        "harmonic_gain.weight", "harmonic_gain.bias", "harmonic_bias.weight", "harmonic_bias.bias"}
            if set(init["missing_keys"]) != expected:
                raise RuntimeError("Coincidence warm-start must lack exactly the8 declared context tensors")
    relation = getattr(model, "harmonic_relation", None)
    relation_initial = {key: value.detach().clone() for key, value in relation.named_parameters()} if relation is not None else {}
    context_initial = {name: getattr(model, name).weight.detach().clone() for name in ("harmonic_gain", "harmonic_bias")} if args.arch.startswith("phase_coincidence_") else {}
    if context_initial:
        context_initial["pitch_projection"] = model.pitch_proj[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    prov = provenance(args)
    initial_hash = state_hash(model.state_dict())
    prov["initial_state_sha256"] = initial_hash
    if hasattr(model, "pitch_mask"):
        prov["context_mask_sha256"] = state_hash({"mask": model.pitch_mask})
        prov["context_mode"] = getattr(model, "context_mode", "harmonic")
    if hasattr(model, "order_mask"):
        prov["order_mask_sha256"] = state_hash({"mask": model.order_mask})
    prov["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    prov["shared_backbone_sha256"] = state_hash({k: v for k, v in model.state_dict().items() if not k.startswith(("pitch_proj.", "harmonic_", "preserve_head.", "residual_head."))})
    atomic_json(out / "provenance.json", prov)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    started = time.monotonic()

    def save(name):
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if args.device == "cuda" else []}
        value = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "args": vars(args), "history": history, "rng": rng, "provenance": prov,
                 "model_sha256": state_hash(model.state_dict())}
        temporary = out / (name + ".tmp")
        torch.save(value, temporary)
        temporary.replace(out / name)

    with (out / "loss_history.jsonl").open("w") as progress:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            sums = {"loss": 0., "spec_loss": 0., "si_snr_loss": 0., "mrstft_loss": 0., "music_loss": 0.}
            batch_digest = hashlib.sha256()
            for accum in range(args.grad_accum_steps):
                sample_base = (step * args.grad_accum_steps + accum) * args.batch_size
                pairs = [legacy.load_train_pair(items[(sample_base + i) % len(items)], args.sample_rate,
                                               args.seconds, sample_base + i, device) for i in range(args.batch_size)]
                mixture = torch.stack([pair[0] for pair in pairs])
                speech = torch.stack([pair[1] for pair in pairs])
                if step in (0, 1, args.steps - 1):
                    batch_digest.update(mixture.detach().cpu().numpy().tobytes())
                    batch_digest.update(speech.detach().cpu().numpy().tobytes())
                mix_spec = torch.stack([legacy.complex_stft(w, n_fft=args.n_fft, hop_length=args.hop_length) for w in mixture])
                ref_spec = torch.stack([legacy.complex_stft(w, n_fft=args.n_fft, hop_length=args.hop_length) for w in speech])
                prediction = model(mix_spec)
                result = prediction.separated_spec
                enhanced = torch.stack([legacy.complex_istft(s, length=mixture.size(-1), n_fft=args.n_fft, hop_length=args.hop_length) for s in result])
                spec_loss = legacy.spectral_consistency_loss(result, ref_spec)
                wav_loss = legacy.si_snr_loss(enhanced, speech)
                mr_loss = legacy.multi_resolution_stft_loss(enhanced, speech) if args.mrstft_weight > 0 else enhanced.new_zeros(())
                loss = args.spectral_weight * spec_loss + args.si_snr_weight * wav_loss + args.mrstft_weight * mr_loss
                music_loss = enhanced.new_zeros(())
                if args.music_weight > 0:
                    from generic_attribution_units import music_attribution_loss
                    music_loss = music_attribution_loss(prediction.music_logits, mix_spec, ref_spec)
                    loss = loss + args.music_weight * music_loss
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Nonfinite loss at step {step}; run invalidated")
                for key, value in zip(sums, (loss, spec_loss, wav_loss, mr_loss, music_loss)):
                    sums[key] += float(value.detach().cpu()) / args.grad_accum_steps
                (loss / args.grad_accum_steps).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
            watched = next(model.parameters())
            before = watched.detach().clone() if step == 0 else None
            music_parameter = model.pitch_proj[0].weight if args.music_weight > 0 else None
            music_before = music_parameter.detach().clone() if step == 0 and music_parameter is not None else None
            optimizer.step()
            row = {"step": step, **sums, "grad_norm": float(norm.detach().cpu()), "update_applied": True,
                   "elapsed_seconds": time.monotonic() - started, "effective_batch_size": args.batch_size * args.grad_accum_steps}
            if relation is not None and (step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1):
                for index, label in ((0, "first"), (2, "output")):
                    parameter = relation[index].weight
                    row["relation_" + label + "_max_change"] = float((parameter.detach() - relation_initial[str(index) + ".weight"]).abs().max().cpu())
                    row["relation_" + label + "_gradient_norm"] = float(parameter.grad.norm().detach().cpu())
            if before is not None:
                row["first_parameter_max_update"] = float((watched.detach() - before).abs().max().cpu())
            if context_initial and (step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1):
                for name, initial in context_initial.items():
                    parameter = model.pitch_proj[0].weight if name == "pitch_projection" else getattr(model, name).weight
                    row[name + "_max_change"] = float((parameter.detach() - initial).abs().max().cpu())
                    row[name + "_gradient_norm"] = float(parameter.grad.norm().detach().cpu())
                scores = model.last_coincidence
                row["coincidence_min"] = float(scores.min().cpu())
                row["coincidence_max"] = float(scores.max().cpu())
                row["coincidence_mean_by_valid_orders"] = {}
                counts = (model.order_mask.sum(-1) > 0).sum(0)
                for count in range(7):
                    selected = counts == count
                    if bool(selected.any()):
                        row["coincidence_mean_by_valid_orders"][str(count)] = float(scores[:, selected].mean().cpu())
            if music_before is not None:
                row["music_parameter_max_update"] = float((music_parameter.detach() - music_before).abs().max().cpu())
            if step in (0, 1, args.steps - 1):
                row["input_sha256"] = batch_digest.hexdigest()
            history.append(row)
            if step == 0 or (step + 1) % args.log_every == 0 or step == args.steps - 1:
                progress.write(json.dumps(row) + "\n")
                progress.flush()
                atomic_json(out / "progress.json", {**row, "steps_total": args.steps,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0})
                print(json.dumps(row), flush=True)
            if (step + 1) % args.save_every == 0:
                save(f"checkpoint_step{step + 1}.pt")
        save("model.pt")
    atomic_json(out / "loss_history.json", history)
    atomic_json(out / "completed.json", {"model_sha256": state_hash(model.state_dict()),
        "initial_state_sha256": initial_hash, "optimizer_sha256": object_hash(optimizer.state_dict()),
        "rng_sha256": object_hash({"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if args.device == "cuda" else []}),
        "steps": len(history), "elapsed_seconds": time.monotonic() - started,
        "parameters_changed": state_hash(model.state_dict()) != initial_hash})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "words", "quality"), default="train")
    p.add_argument("--arch", default="phase_lite")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    for key in ("checkpoint", "init-checkpoint"):
        p.add_argument("--" + key, default="")
    for key, default in (("steps", 3000), ("batch-size", 12), ("grad-accum-steps", 1), ("channels", 32),
                         ("blocks", 6), ("sample-rate", 16000), ("n-fft", 1024), ("hop-length", 256),
                         ("save-every", 1000), ("log-every", 100), ("seed", 3407), ("limit", 0)):
        p.add_argument("--" + key, type=int, default=default)
    for key, default in (("seconds", 3.), ("lr", 3e-5), ("weight-decay", 1e-4), ("spectral-weight", 1.),
                         ("si-snr-weight", .001), ("mrstft-weight", 0.), ("max-grad-norm", 1.), ("music-weight", 0.)):
        p.add_argument("--" + key, type=float, default=default)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--keep-snrs", default="-5,0,5,10")
    p.add_argument("--allow-nondeterministic", action="store_true")
    args = p.parse_args()
    if args.music_weight < 0 or not np.isfinite(args.music_weight):
        p.error("music weight must be finite and nonnegative")
    if args.mode == "train" and args.arch.startswith("phase_attributed_") != (args.music_weight > 0):
        p.error("Attribution training requires its predeclared positive music weight, and vice versa")
    if min(args.steps, args.batch_size, args.grad_accum_steps, args.save_every, args.log_every) < 1:
        p.error("steps, batch, accumulation and logging intervals must be positive")
    if args.mode == "train":
        train(args)
    else:
        configure(args.seed, not args.allow_nondeterministic)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        evaluation = provenance(args)
        evaluation["checkpoint_sha256"] = sha_file(args.checkpoint)
        if args.mode == "words":
            bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
            recognizer = bundle.get_model()
            cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(bundle._path).name
            fingerprint = sha_file(cached)
            reference = Path(__file__).parent / "recognizer_reference.json"
            expected = json.loads(reference.read_text())["sha256"]
            if fingerprint != expected:
                raise RuntimeError("Frozen recognizer weights differ from the source-server reference")
            evaluation.update({"recognizer": "torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H",
                "decoder": "greedy CTC; legacy normalize_text",
                "cached_recognizer_weights": {cached.name: fingerprint},
                "loaded_recognizer_state_sha256": state_hash(recognizer.state_dict())})
            atomic_json(out / "provenance.json", evaluation)
            loaded_bundle = SimpleNamespace(get_model=lambda: recognizer, get_labels=bundle.get_labels)
            with patch.object(legacy.torchaudio.pipelines, "WAV2VEC2_ASR_BASE_960H", loaded_bundle):
                legacy.run_words(args)
        else:
            atomic_json(out / "provenance.json", evaluation)
            legacy.run_quality(args)


if __name__ == "__main__":
    main()
