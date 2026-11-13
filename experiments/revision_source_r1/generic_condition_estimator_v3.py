"""Full-resolution independent template estimators; training only, no ASR loss."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import generic_condition_estimator as estimate

VARIANTS = ("sym", "asym", "corr")
ACTIVE_THRESHOLD = .1
ARM = "harmonic_fc"


class FullEstimator(nn.Module):
    """Input is linear magnitude; output is log1p template power and logits.

    Passing mask=None allocates checkpoint-loading placeholders. A valid mask
    must be loaded before forward; no default harmonic coordinates are assumed.
    """

    def __init__(self, variant, mask=None):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self._mask_ready = mask is not None
        template = torch.zeros(88, 513) if mask is None else mask.detach().float().cpu().clone()
        if mask is not None:
            self.validate_mask(template)
        self.register_buffer("template_mask", template)
        bins = torch.arange(513) * 8 // 513
        pool = F.one_hot(bins, num_classes=8).T.float()
        self.register_buffer("frequency_pool", pool / pool.sum(-1, keepdim=True))
        self.register_load_state_dict_post_hook(self._loaded)
        layers = []
        for a, b, dilation in zip((1, 32, 48, 64), (32, 48, 64, 64), (1, 2, 4, 8)):
            layers.extend((nn.Conv2d(a, b, 3, padding=(dilation, 1), dilation=(dilation, 1)),
                           nn.GroupNorm(8, b), nn.SiLU()))
        self.local = nn.Sequential(*layers)
        self.recurrent = nn.GRU(64 * 8 + (8 if variant == "corr" else 0), 160,
                                num_layers=2, batch_first=True, bidirectional=True)
        self.fusion = nn.Sequential(nn.Conv2d(64 + 320 + 1 + (variant == "corr"), 64, 1), nn.SiLU())
        self.output_head = nn.Conv2d(64, 2, 1)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    @staticmethod
    def validate_mask(mask):
        # Keep empty rows from the frozen FFT template instead of changing its coordinates.
        if (mask.shape != (88, 513) or not bool(torch.isfinite(mask).all())
                or bool((mask < 0).any()) or not bool(mask.sum() > 0)):
            raise ValueError("Expected a finite nonnegative nonzero 88x513 harmonic mask")

    def _loaded(self, module, incompatible_keys):
        self.validate_mask(self.template_mask)
        self._mask_ready = True

    def forward(self, magnitude, mixture_log_template, first_log_template=None):
        if not self._mask_ready:
            raise ValueError("Load a checkpoint or provide harmonic coordinates before forward")
        if magnitude.ndim != 3 or magnitude.shape[1] != 513:
            raise ValueError("Expected linear magnitude [batch,513,time]")
        b, _, t = magnitude.shape
        if mixture_log_template.shape != (b, 88, t):
            raise ValueError("Mixture template must be aligned [batch,88,time]")
        if self.variant == "corr":
            if first_log_template is None or first_log_template.shape != (b, 88, t):
                raise ValueError("corr requires the aligned frozen first-pass template")
        elif first_log_template is not None:
            raise ValueError("Only corr accepts first-pass features")
        spectrum = torch.log1p(magnitude)
        normalized = ((spectrum - spectrum.mean((1, 2), keepdim=True))
                      / spectrum.std((1, 2), keepdim=True, unbiased=False).clamp_min(.1))
        local = self.local(normalized[:, None])
        projection = self.template_mask / self.template_mask.sum(-1, keepdim=True).clamp_min(1.)
        harmonic = torch.einsum("bcft,pf->bcpt", local, projection)
        pooled = torch.einsum("bcft,kf->bckt", local, self.frequency_pool)
        context = pooled.permute(0, 3, 1, 2).reshape(b, t, 64 * 8)
        center = mixture_log_template.mean((1, 2), keepdim=True)
        scale = mixture_log_template.std((1, 2), keepdim=True, unbiased=False).clamp_min(.1)
        features = [harmonic, ((mixture_log_template - center) / scale)[:, None]]
        if self.variant == "corr":
            first = (first_log_template - center) / scale
            context = torch.cat((context, first.reshape(b, 8, 11, t).mean(2).transpose(1, 2)), -1)
            features.append(first[:, None])
        context, _ = self.recurrent(context)
        features.append(context.transpose(1, 2)[:, :, None].expand(-1, -1, 88, -1))
        mask_logits, confidence = self.output_head(self.fusion(torch.cat(features, 1))).unbind(1)
        predicted = torch.log1p(mask_logits.sigmoid() * torch.expm1(mixture_log_template))
        return predicted, confidence


def objective(predicted, confidence, clean, variant):
    error = predicted - clean
    active = clean > ACTIVE_THRESHOLD
    weight = 1. + ((error < 0) & active).to(error.dtype) if variant == "asym" else 1.
    value = (error.abs() * weight).mean()
    label = torch.exp(-error.detach().abs() / .5)
    auxiliary = F.binary_cross_entropy_with_logits(confidence, label)
    return value + .1 * auxiliary, value, auxiliary


def verify_cache(ev, data, cache):
    gate_file = cache / "data_gate.json"
    gate = json.loads(gate_file.read_text())
    if not gate["passed"] or gate["hostname"] != socket.gethostname():
        raise ValueError("Requires this host's previously verified full data cache")
    if ev.sha_file(data / "verification.json") != gate["reference_inventory_sha256"]:
        raise ValueError("Reference inventory differs from cache preparation")
    if not json.loads((data / "verification.json").read_text())["passed"]:
        raise ValueError("Reference inventory did not pass validation")
    if set(gate["manifests"]) != {"train", "dev"}:
        raise ValueError("Unexpected cache manifest scope")
    for kind, digest in gate["manifests"].items():
        if ev.sha_file(data / "manifests" / f"{kind}.jsonl") != digest:
            raise ValueError(f"Changed {kind} manifest")
    rows = estimate.load_rows(ev, data)
    if len(rows["train"]) != gate["train_rows"] or len(rows["dev"]) != gate["dev_rows"]:
        raise ValueError("Cache row counts differ")
    tracks = {row["music_audio"] for _, row, _ in rows["train"]}
    if tracks != set(gate["train_music"]) or len(tracks) != gate["train_tracks"]:
        raise ValueError("Cache music inventory differs from training")
    for path in sorted(tracks):
        record = gate["train_music"][path]
        if ev.sha_file(record["path"]) != record["sha256"]:
            raise ValueError(f"Cached music content changed: {path}")
        wave = np.load(record["path"], mmap_mode="r", allow_pickle=False)
        if wave.ndim != 1 or wave.dtype != np.float32 or len(wave) != record["samples"]:
            raise ValueError(f"Cached music shape changed: {path}")
    return gate, rows["train"]


def save_checkpoint(ev, out, module, optimizer, step, args, template_sha, protocol_sha):
    path = out / f"checkpoint_step{step}.pt"
    temporary = path.with_suffix(".partial")
    state = module.state_dict()
    if any(not bool(torch.isfinite(p).all()) for p in module.parameters()):
        raise ValueError("Nonfinite parameters before checkpoint")
    with temporary.open("xb") as stream:
        torch.save(dict(architecture="full_v3", variant=args.variant, arm=ARM, seed=args.seed,
                        step=step, smoke=args.smoke, model=state, optimizer=optimizer.state_dict(),
                        sha256=ev.state_hash(state), template_sha256=template_sha,
                        protocol_sha256=protocol_sha), stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return path


def train(ev, base, data, cache, out, args):
    gate, rows = verify_cache(ev, data, cache)
    reference = data.parent / "training" / f"seed3407_stage3_{ARM}" / "checkpoint_step3000.pt"
    reference_sha = ev.sha_file(reference)
    saved = torch.load(reference, map_location="cpu", weights_only=True)
    recipe = saved["args"]
    if (recipe.get("sample_rate", 16000), recipe.get("n_fft", 1024), recipe.get("hop_length", 256)) != (16000, 1024, 256):
        raise ValueError("Unsupported reference time-frequency grid")
    original = base.factory(recipe["arch"], recipe["channels"], recipe["blocks"], sample_rate=16000, n_fft=1024)
    original.load_state_dict(saved["model"], strict=True)
    original_sha = ev.state_hash(original.state_dict())
    if saved.get("model_sha256", original_sha) != original_sha or ev.sha_file(reference) != reference_sha:
        raise ValueError("Reference checkpoint identity mismatch")
    mask = original.pitch_mask.detach().cpu().float().clone()
    FullEstimator.validate_mask(mask)
    template_sha = ev.tensor_hash(mask)
    del original, saved
    frontend = None
    if args.variant == "corr":
        frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=reference), base, torch, None, None)
        if (frontend.details["loaded_state_sha256"] != original_sha
                or ev.tensor_hash(frontend.model.pitch_mask.cpu()) != template_sha):
            raise ValueError("Frozen first-pass frontend identity mismatch")
    torch.manual_seed(args.seed)
    module = FullEstimator(args.variant, mask).cuda().train()
    mask = mask.cuda()
    parameters = sum(p.numel() for p in module.parameters())
    optimizer = torch.optim.AdamW(module.parameters(), lr=3e-4)
    order = np.random.default_rng(args.seed).permutation(len(rows))
    rows = [rows[i] for i in order]
    loader = torch.utils.data.DataLoader(estimate.Chunks(rows, gate["train_music"], args.steps, args.seed),
        batch_size=12, num_workers=4, pin_memory=True, multiprocessing_context="spawn")
    sources = {str(Path(path).resolve()): ev.sha_file(path) for path in (__file__, estimate.__file__, ev.__file__)}
    ev.json_new(out / "protocol.json", dict(architecture="full_v3", variant=args.variant, arm=ARM,
        seed=args.seed, steps=args.steps, smoke=args.smoke, batch=12, seconds=3, precision="fp32",
        optimizer="AdamW", lr=3e-4, betas=[.9, .999], eps=1e-8, weight_decay=.01,
        snr=list(estimate.SNR), parameters=parameters, parameter_target=[1000000, 2000000],
        frequency_dilations=[1, 2, 4, 8], temporal_gru_hidden=160, temporal_gru_layers=2,
        input="utterance-normalized log1p of full 513-bin linear magnitude",
        output="log1p(sigmoid(mask_logits) * expm1(mixture_log_template))",
        bounded_output=True, oracle_ratio_may_exceed_one=True, active_threshold=ACTIVE_THRESHOLD,
        active_rule="clean_log_template > 0.1", underestimate_weight=2 if args.variant == "asym" else 1,
        confidence_target="exp(-abs(detached_log_error)/0.5)", confidence_loss_weight=.1,
        requires_extra_frontend_pass=frontend is not None, frontend_gradients=False,
        reference_checkpoint=str(reference), reference_checkpoint_sha256=reference_sha,
        reference_state_sha256=original_sha, template_sha256=template_sha,
        template_empty_rows=(mask.sum(-1)==0).nonzero().flatten().cpu().tolist(),
        data_gate_sha256=ev.sha_file(cache / "data_gate.json"),
        reference_inventory_sha256=gate["reference_inventory_sha256"],
        manifests=gate["manifests"], cached_music_hashes_rechecked=len(gate["train_music"]),
        raw_audio_validation="reused full hashes from cache preparation on this host; not rehashed by this invocation",
        sources=sources, frozen_sources=ev.source_provenance(SimpleNamespace(frozen=args.root / "scripts/generic_frozen_20261027")),
        hostname=socket.gethostname(), gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
        deterministic_algorithms=True, cudnn_benchmark=False, tf32=False))
    protocol_sha = ev.sha_file(out / "protocol.json")
    initial = ev.state_hash(dict(module.named_parameters()))
    torch.cuda.synchronize()
    baseline_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    path = None
    with (out / "training.jsonl").open("x") as log, (out / "checkpoints.jsonl").open("x") as checkpoints:
        for step, (mix, speech) in enumerate(loader, 1):
            mix, speech = mix.cuda(non_blocking=True), speech.cuda(non_blocking=True)
            with torch.no_grad():
                power = estimate.spectral_power(base, mix)
                energy = estimate.log_template(power, mask)
                clean = estimate.log_template(estimate.spectral_power(base, speech), mask)
                first = None
                if frontend is not None:
                    waves = torch.stack([frontend(wave) for wave in mix])
                    first = estimate.log_template(estimate.spectral_power(base, waves), mask)
            magnitude = power.sqrt()
            if step == 1:
                with torch.no_grad():
                    left, right = module(magnitude, energy, first), module(magnitude, energy, first)
                    for a, b in zip(left, right):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    if (not all(bool(a.isfinite().all()) for a in left)
                            or bool((left[0] < 0).any()) or bool((left[0] > energy + 1e-6).any())):
                        raise ValueError("First forward is nonfinite or violates output bounds")
            prediction, confidence = module(magnitude, energy, first)
            loss, value, auxiliary = objective(prediction, confidence, clean, args.variant)
            if not bool(loss.isfinite()):
                raise ValueError(f"Nonfinite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(module.parameters(), 5., error_if_nonfinite=True)
            if step == 1 and not bool(module.output_head.weight.grad[0].abs().sum() > 0):
                raise ValueError("Mask head did not receive a nonzero gradient")
            optimizer.step()
            if step == 1:
                updated = ev.state_hash(dict(module.named_parameters()))
                if initial == updated:
                    raise ValueError("First step did not update trainable parameters")
                if any(not bool(p.isfinite().all()) for p in module.parameters()):
                    raise ValueError("First update produced nonfinite parameters")
                if frontend is not None and any(p.grad is not None for p in frontend.model.parameters()):
                    raise ValueError("Frozen first-pass frontend acquired gradients")
                ev.json_new(out / "first_update.json", dict(initial=initial, updated=updated,
                    repeat_forward_exact=True, finite_loss=True, mask_gradient_nonzero=True,
                    loss=float(loss.detach()), gradient_norm=float(gradient_norm), smoke=args.smoke))
            if step == 1 or step % 100 == 0 or step == args.steps:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - started
                row = dict(step=step, loss=float(loss.detach()), log_l1=float(value.detach()),
                    confidence_bce=float(auxiliary.detach()), gradient_norm=float(gradient_norm),
                    elapsed_seconds=elapsed, mean_seconds_per_step=elapsed / step,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(row, flush=True)
            if step % 1000 == 0 or step == args.steps:
                if any(ev.sha_file(name) != digest for name, digest in sources.items()):
                    raise ValueError("Training source changed during the run")
                if ev.sha_file(cache / "data_gate.json") != json.loads((out / "protocol.json").read_text())["data_gate_sha256"]:
                    raise ValueError("Data gate changed during training")
                path = save_checkpoint(ev, out, module, optimizer, step, args, template_sha, protocol_sha)
                checkpoints.write(json.dumps(dict(step=step, path=str(path), sha256=ev.sha_file(path))) + "\n")
                checkpoints.flush()
                os.fsync(checkpoints.fileno())
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    if step != args.steps or path is None:
        raise ValueError("Training ended before the fixed budget")
    if frontend is not None and ev.state_hash(frontend.model.state_dict()) != original_sha:
        raise ValueError("Frozen first-pass frontend changed")
    if ev.sha_file(reference) != reference_sha:
        raise ValueError("Reference checkpoint file changed")
    ev.json_new(out / "training_summary.json", dict(architecture="full_v3", variant=args.variant,
        steps=step, seed=args.seed, smoke=args.smoke, parameters=parameters,
        elapsed_seconds=elapsed, mean_seconds_per_step=elapsed / step,
        final_checkpoint=str(path), final_checkpoint_sha256=ev.sha_file(path),
        final_state_sha256=ev.state_hash(module.state_dict()), template_sha256=template_sha,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        baseline_allocated_mib=baseline_memory / 2**20,
        requires_extra_frontend_pass=frontend is not None, protocol_sha256=protocol_sha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.steps = args.steps if args.steps is not None else (200 if args.smoke else 20000)
    if args.seed != 3407:
        parser.error("This protocol fixes seed 3407")
    if args.smoke:
        if "smoke" not in args.out.name or not 1 <= args.steps <= 200:
            parser.error("Smoke requires a smoke output directory and 1..200 steps")
    elif args.steps != 20000:
        parser.error("Formal training requires exactly 20000 steps")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(args.root / "scripts/generic_supplement_20261101"))
    import generic_evaluate as ev
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no silent CPU/batch/precision fallback")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    base = ev.runtime(args.root / "scripts/generic_frozen_20261027")
    data = args.root / "runs/generic_supplement_20261101/data"
    train(ev, base, data, args.cache, ev.claim_output(args.out), args)


if __name__ == "__main__":
    main()
