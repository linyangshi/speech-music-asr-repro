"""Scratch official ConvTasNet, fixed source order and matched update budget.

Imports of torch/torchaudio are deferred so protocol tests run without them.
An existing output directory is never reused, including after a failed run.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path('/home/linyangshi/speech_music_asr_repro')
FACTORY = 'torchaudio.models.conv_tasnet_base'
MODEL_CLASS = 'torchaudio.models.ConvTasNet'
STAGES = ((0, 6000, 1e-4, 0), (6000, 9000, 3e-5, 0), (9000, 12000, 1e-5, 3000))


def arguments(root, manifest, out_dir, seed=3407, steps=12000, device='cuda', gate=False):
    if seed < 0 or device not in ('cpu', 'cuda'):
        raise ValueError('Invalid seed or device')
    if steps != 12000 and not (gate and steps == 3):
        raise ValueError('Formal budget is exactly 12000 updates; gates use 3')
    if device != 'cuda' and not gate:
        raise ValueError('Formal training requires CUDA; no CPU fallback')
    effective_batch = 2 if gate and device == 'cpu' else 12
    return SimpleNamespace(root=str(Path(root).resolve()), manifest=str(Path(manifest).resolve()),
        out_dir=str(Path(out_dir).resolve()), seed=seed, steps=3 if gate else steps,
        device=device, gate=gate, batch_size=effective_batch, effective_batch_size=effective_batch,
        micro_batch_size=2, grad_accum_steps=effective_batch//2,
        seconds=1. if gate and device == 'cpu' else 3., sample_rate=16000,
        num_sources=2, model_class=MODEL_CLASS, model_factory=FACTORY, arch='convtasnet',
        speech_output_index=0, music_output_index=1, pretrained=False, init_checkpoint='',
        precision='FP32', weight_decay=1e-4, max_grad_norm=1., save_every=1000,
        log_every=1 if gate else 100, allow_nondeterministic=False)


def update_plan(step, batch_size=12):
    """Use the parent's stage-local indices for BOTH manifest lookup and cropping."""
    if not 0 <= step < 12000 or batch_size <= 0:
        raise ValueError('Step or batch outside fixed protocol')
    for stage, (start, stop, lr, sample_offset) in enumerate(STAGES, 1):
        if step < stop:
            return dict(stage=stage, stage_step=step-start, lr=lr,
                        optimizer_reset=step == start,
                        sample_start=(sample_offset+step-start)*batch_size)
    raise AssertionError('Unreachable update')


def fixed_order_loss(estimated, mixed, clean, si_snr_loss):
    """No permutation search: source 0 = speech, source 1 = mixed minus speech."""
    if tuple(estimated.shape) != (mixed.shape[0], 2, mixed.shape[-1]) or mixed.shape != clean.shape:
        raise ValueError('Expected [batch, 2, time] output and aligned [batch, time] pairs')
    speech = si_snr_loss(estimated[:, 0, :], clean)
    music = si_snr_loss(estimated[:, 1, :], mixed-clean)
    return (speech+music)/2, speech, music


def microbatch_indices(step, batch_size=12, micro_batch_size=2):
    if micro_batch_size <= 0 or batch_size % micro_batch_size:
        raise ValueError('Effective batch must contain whole fixed-size microbatches')
    start = update_plan(step, batch_size)['sample_start']
    return [list(range(start+i, start+i+micro_batch_size))
            for i in range(0, batch_size, micro_batch_size)]


def accumulate_gradients(model, args, step, items, torch, legacy, device, observation,
                         capture_input=False):
    """One effective batch; caller zeros, clips and steps exactly once outside this loop."""
    chunks = microbatch_indices(step, args.batch_size, args.micro_batch_size)
    if len(chunks) != args.grad_accum_steps or args.effective_batch_size != args.batch_size:
        raise RuntimeError('Explicit accumulation protocol drift')
    metrics = dict(loss=0., speech_si_snr_loss=0., music_si_snr_loss=0.,
                   samples_consumed=0, microbatch_calls=0, sample_indices=[])
    input_parts = [[], []]
    for indices in chunks:
        pairs = [legacy.load_train_pair(items[index % len(items)], args.sample_rate,
            args.seconds, index, device) for index in indices]
        mixed, clean = [torch.stack([pair[k] for pair in pairs]) for k in (0, 1)]
        for waves in (mixed, clean):
            if waves.dtype != torch.float32 or not bool(torch.isfinite(waves).all()):
                raise RuntimeError('Nonfinite or non-FP32 training waveform')
        estimated = model(mixed.unsqueeze(1))
        losses = fixed_order_loss(estimated, mixed, clean, legacy.si_snr_loss)
        if not all(bool(torch.isfinite(value)) for value in losses):
            raise RuntimeError('Nonfinite fixed-order SI-SNR loss')
        (losses[0]/args.grad_accum_steps).backward()
        observation['actual_backward_calls'] += 1
        observation['actual_samples_consumed'] += len(indices)
        for key, value in zip(('loss', 'speech_si_snr_loss', 'music_si_snr_loss'), losses):
            metrics[key] += float(value.detach().cpu())/args.grad_accum_steps
        metrics['samples_consumed'] += len(indices)
        metrics['microbatch_calls'] += 1
        metrics['sample_indices'].extend(indices)
        if capture_input:
            for parts, waves in zip(input_parts, (mixed, clean)):
                parts.append(waves.detach().cpu().contiguous().numpy().tobytes())
        del losses, estimated, mixed, clean, pairs
    if capture_input:
        # Match the parent's hash of the full mixed batch followed by the full clean batch.
        digest = hashlib.sha256()
        for parts in input_parts:
            for part in parts:
                digest.update(part)
        metrics['input_sha256'] = digest.hexdigest()
    return metrics


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_runtime(root):
    root = Path(root)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8') not in (':4096:8', ':16:8'):
        raise RuntimeError('Invalid deterministic CUBLAS_WORKSPACE_CONFIG')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    path = root/'scripts/generic_supplement_20261031/generic_training.py'
    spec = importlib.util.spec_from_file_location('generic_comparison_previous', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    torch, base, _ = previous.load_runtime(frozen=root/'scripts/generic_frozen_20261027',
        feature=root/'scripts/generic_refinement_20261027/generic_feature_training.py')
    import torchaudio
    return previous, torch, torchaudio, base


def source_hashes(previous, base, torchaudio):
    frozen = Path(base.__file__).resolve().parent
    files = set(frozen.glob('*.py')) | set((frozen/'src').rglob('*.py'))
    files.update(Path(p).resolve() for p in (__file__, previous.__file__,
        inspect.getsourcefile(torchaudio.models.conv_tasnet_base), base.legacy.__file__))
    return {str(path): sha_file(path) for path in sorted(files)}


def validate_history(history, args, observation):
    if len(history) != args.steps or observation.get('actual_optimizer_calls') != args.steps:
        raise RuntimeError('Actual optimizer budget differs from protocol')
    if not 0 < observation.get('first_optimizer_max_parameter_update', 0) < math.inf:
        raise RuntimeError('No finite nonzero first parameter update')
    expected_resets = [start for start, _, _, _ in STAGES if start < args.steps]
    if observation.get('optimizer_reset_steps') != expected_resets:
        raise RuntimeError('Optimizer was not reset at each stage boundary')
    if (args.micro_batch_size != 2 or args.effective_batch_size != args.batch_size
            or args.grad_accum_steps*args.micro_batch_size != args.batch_size
            or observation.get('actual_backward_calls') != args.steps*args.grad_accum_steps
            or observation.get('actual_samples_consumed') != args.steps*args.batch_size):
        raise RuntimeError('Accumulation or effective sample budget differs from protocol')
    fields = ('loss', 'speech_si_snr_loss', 'music_si_snr_loss', 'grad_norm',
              'step_seconds', 'elapsed_seconds', 'cuda_seconds')
    for step, row in enumerate(history):
        plan = update_plan(step, args.batch_size)
        if row.get('step') != step or row.get('update_applied') is not True:
            raise RuntimeError('Noncontiguous or skipped optimizer update')
        if any(row.get(key) != value for key, value in plan.items()):
            raise RuntimeError('Sampling, learning rate or reset schedule drift')
        expected_indices = [i for chunk in microbatch_indices(step, args.batch_size, 2) for i in chunk]
        if (row.get('sample_indices') != expected_indices or row.get('samples_consumed') != args.batch_size
                or row.get('microbatch_calls') != args.grad_accum_steps
                or row.get('effective_batch_size') != args.batch_size
                or row.get('micro_batch_size') != 2 or row.get('grad_accum_steps') != args.grad_accum_steps):
            raise RuntimeError('Microbatch indices, source pairing or accumulation budget drift')
        if any(not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) for key in fields):
            raise RuntimeError('Missing or nonfinite training measurement')
        if row['grad_norm'] < 0 or row['step_seconds'] <= 0 or row['cuda_seconds'] < 0:
            raise RuntimeError('Invalid gradient or timing observation')
        if not math.isclose(row['loss'], (row['speech_si_snr_loss']+row['music_si_snr_loss'])/2,
                            abs_tol=1e-5, rel_tol=1e-5):
            raise RuntimeError('Loss does not average both fixed sources')
    if history[0]['grad_norm'] <= 0:
        raise RuntimeError('First gradient must be finite and nonzero')
    for step in (0, min(1, args.steps-1), args.steps-1):
        if not history[step].get('input_sha256'):
            raise RuntimeError('Missing input identity')


def train(args, previous, torch, torchaudio, base, out):
    base.configure(args.seed, True)
    device = torch.device(args.device)
    if args.device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Exactly one visible CUDA GPU required; no fallback')
        torch.cuda.set_device(0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    items = base.legacy.read_jsonl(args.manifest)
    if not items:
        raise ValueError('Empty training manifest')
    model = torchaudio.models.conv_tasnet_base(num_sources=2).to(device=device, dtype=torch.float32)
    model.train()
    initial = base.state_hash(model.state_dict())
    sources = source_hashes(previous, base, torchaudio)
    provenance = base.provenance(args)
    provenance.update(model_factory=FACTORY, model_class=MODEL_CLASS, num_sources=2,
        source_order=['speech', 'music'], inference_source_index=0, permutation_search=False,
        pretrained=False, scratch=True, loss='mean negative SI-SNR of speech and mixture-clean',
        effective_batch_size=args.effective_batch_size, micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps, loss_divisor_per_microbatch=args.grad_accum_steps,
        gradient_clipping='once after all microbatches, before one optimizer update',
        capacity_adaptation='Explicit fixed microbatch2 accumulation; no automatic fallback',
        capacity_failure_evidence=str(Path(args.root)/'runs/generic_comparison_capacity_smoke_20261101_v2/failure.json'),
        initial_state_sha256=initial, trainable_parameters=sum(p.numel() for p in model.parameters()),
        comparison_sources=sources, comparison_source_bundle_sha256=hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        stages=[dict(start=start, stop=stop, lr=lr, sample_offset_steps=offset)
                for start, stop, lr, offset in STAGES],
        sampling='legacy.load_train_pair; stage-local sequential indices; no shuffle',
        optimizer='AdamW, reset at 0/6000/9000, no scheduler', manifest_items=len(items),
        selection='fixed endpoint, no dev/test model selection', gate_only=args.gate)
    if provenance['strict_determinism'] is not True:
        raise RuntimeError('Strict deterministic algorithms are not enabled')
    write_json(out/'provenance.json', provenance)
    observation = {'actual_optimizer_calls': 0, 'optimizer_reset_steps': [],
                   'actual_backward_calls': 0, 'actual_samples_consumed': 0}
    history, started, optimizer = [], time.monotonic(), None
    total_cuda = 0.

    def save(step):
        path = out/('checkpoint_step'+str(step)+'.pt')
        value = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), args=vars(args),
            history=history, provenance=provenance, num_sources=2, model_class=MODEL_CLASS,
            model_factory=FACTORY, model_sha256=base.state_hash(model.state_dict()),
            optimizer_observation=dict(observation),
            rng={'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()
                 if args.device == 'cuda' else []})
        temporary = path.with_name(path.name+'.tmp')
        with temporary.open('xb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        temporary.unlink()
        return path

    with (out/'loss_history.jsonl').open('x') as stream:
        for step in range(args.steps):
            tick = time.monotonic()
            plan = update_plan(step, args.batch_size)
            if plan['optimizer_reset']:
                optimizer = torch.optim.AdamW(model.parameters(), lr=plan['lr'],
                    weight_decay=args.weight_decay)
                previous.observe_optimizer(optimizer, observation)
                observation['optimizer_reset_steps'].append(step)
            optimizer.zero_grad(set_to_none=True)
            if args.device == 'cuda':
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
            metrics = accumulate_gradients(model, args, step, items, torch, base.legacy,
                device, observation, capture_input=step in (0, 1, args.steps-1, 5999, 6000, 8999, 9000))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm,
                                                  error_if_nonfinite=True)
            if step == 0 and not float(norm.detach().cpu()) > 0:
                raise RuntimeError('No first-step gradient')
            optimizer.step()
            if step == 0 and not 0 < observation.get('first_optimizer_max_parameter_update', 0) < math.inf:
                raise RuntimeError('First optimizer call did not change parameters')
            cuda_seconds = 0.
            if args.device == 'cuda':
                end.record()
                end.synchronize()
                cuda_seconds = begin.elapsed_time(end)/1000.
            total_cuda += cuda_seconds
            row = dict(step=step, updates_completed=step+1, **plan,
                **metrics, grad_norm=float(norm.detach().cpu()),
                update_applied=True, effective_batch_size=args.batch_size,
                micro_batch_size=args.micro_batch_size, grad_accum_steps=args.grad_accum_steps,
                step_seconds=time.monotonic()-tick, elapsed_seconds=time.monotonic()-started,
                cuda_seconds=cuda_seconds)
            if step == 0:
                row['first_parameter_max_update'] = observation['first_optimizer_max_parameter_update']
            history.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            if step == 0 or (step+1) % args.log_every == 0 or step+1 == args.steps:
                stream.flush()
                write_json(out/'optimizer_observation.json', observation)
                write_json(out/'progress.json', dict(status='training', steps_total=args.steps, **row,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else 0,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if args.device == 'cuda' else 0))
                print(json.dumps(row, allow_nan=False), flush=True)
            if (step+1) % args.save_every == 0 or step+1 == args.steps:
                endpoint = save(step+1)
    os.link(endpoint, out/'model.pt')
    write_json(out/'loss_history.json', history)
    write_json(out/'optimizer_observation.json', observation)
    validate_history(history, args, observation)
    checkpoint = torch.load(out/'model.pt', map_location='cpu', weights_only=True)
    if checkpoint['history'] != history or checkpoint['args'] != vars(args) or checkpoint['provenance'] != provenance:
        raise RuntimeError('Checkpoint, history or provenance differs')
    final_hash = base.state_hash(checkpoint['model'])
    if final_hash == initial or final_hash != checkpoint['model_sha256']:
        raise RuntimeError('Final checkpoint identity or update differs')
    counts = previous.optimizer_steps(checkpoint['optimizer'], update_plan(args.steps-1)['stage_step']+1)
    previous.finite_tensors(checkpoint['model'], torch)
    previous.finite_tensors(checkpoint['optimizer'], torch)
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in checkpoint['model'].values()):
        raise RuntimeError('Checkpoint is not FP32')
    if provenance['manifest_sha256'] != sha_file(args.manifest) or sources != source_hashes(previous, base, torchaudio):
        raise RuntimeError('Source or training manifest changed during execution')
    model.load_state_dict(checkpoint['model'], strict=True)
    report = dict(passed=True, steps=args.steps, formal_training=not args.gate, gate_only=args.gate,
        checkpoint=str(out/'model.pt'), checkpoint_sha256=sha_file(out/'model.pt'),
        model_sha256=final_hash, initial_state_sha256=initial, parameters=provenance['trainable_parameters'],
        num_sources=2, model_class=MODEL_CLASS, model_factory=FACTORY, inference_source_index=0,
        effective_batch_size=args.effective_batch_size, micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        manifest_sha256=provenance['manifest_sha256'], strict_determinism=True,
        final_optimizer_steps=counts, **observation, elapsed_seconds=time.monotonic()-started,
        training_step_seconds_mean=sum(r['step_seconds'] for r in history)/args.steps,
        cuda_seconds_total=total_cuda,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else 0,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if args.device == 'cuda' else 0,
        gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)
    write_json(out/'completed.json', dict(report, parameters_changed=True, status='complete'))
    write_json(out/'verified_training.json', report)
    write_json(out/'progress.json', dict(report, status='complete', updates_completed=args.steps,
        steps_total=args.steps, last_loss=history[-1]['loss']))
    return report


def execute(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'claim.json', dict(args=vars(args), pid=os.getpid(), hostname=socket.gethostname()))
    try:
        return train(args, *load_runtime(args.root), out)
    except Exception as exc:
        # Preserve the full failed run; never retry with a smaller batch or another device.
        failure = dict(error_type=type(exc).__name__, error=str(exc),
            traceback=traceback.format_exc(), args=vars(args), automatic_fallback=False,
            action='Inspect failure; CUDA OOM requires explicit protocol review, not batch reduction')
        torch = sys.modules.get('torch')
        if args.device == 'cuda' and torch is not None and torch.cuda.is_initialized():
            try:
                failure['cuda_memory'] = dict(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    allocated_mib=torch.cuda.memory_allocated()/2**20,
                    reserved_mib=torch.cuda.memory_reserved()/2**20)
            except Exception as memory_error:
                failure['cuda_memory_error'] = str(memory_error)
        write_json(out/'failure.json', failure)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--gate', action='store_true',
        help='Three optimizer updates; microbatch2; CPU effective2/1s or CUDA effective12/3s (accum6)')
    options = parser.parse_args()
    report = execute(arguments(**vars(options)))
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
