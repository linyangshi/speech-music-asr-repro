"""Fixed-budget supplemental training without changing the frozen enhancer."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

ROOT = Path('/home/linyangshi/speech_music_asr_repro')
SEEDS = (3407, 2026, 42, 1234, 5678)
ARCHES = {'none': 'phase_lite', 'harmonic': 'phase_aligned_harmonic_mid',
          'ordinary': 'phase_aligned_ordinary_mid', 'shuffled': 'phase_fixed_shuffled'}


def load_runtime(root=ROOT):
    path = Path(root) / 'scripts/generic_supplement_20261031/generic_training.py'
    spec = importlib.util.spec_from_file_location('generic_previous_rental', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    torch, base, feature = previous.load_runtime()
    return previous, torch, base, feature


def arguments(stage, seed, arm, feature, manifest, out, parent='', device='cuda', gate=False):
    if seed not in SEEDS or arm not in ARCHES or stage not in (1, 2, 3):
        raise ValueError('Unregistered supplemental configuration')
    if (stage == 1 and (parent or arm != 'none')) or (stage != 1 and not parent):
        raise ValueError('Invalid scratch/continuation dependency')
    if feature and stage != 3:
        raise ValueError('Feature consistency belongs only to the final stage')
    if device != 'cuda' and not gate:
        raise ValueError('Formal training requires CUDA')
    values = dict(arch=ARCHES[arm], seed=seed, manifest=str(manifest), out_dir=str(out),
                  init_checkpoint=str(parent), device=device, batch_size=12, seconds=3.,
                  channels=32, blocks=6, sample_rate=16000, n_fft=1024, hop_length=256,
                  steps=6000 if stage == 1 else 3000, lr={1: 1e-4, 2: 3e-5, 3: 1e-5}[stage],
                  feature_weight=.02 if feature else 0., feature_ramp_steps=500,
                  sample_offset_steps=3000 if stage == 3 else 0,
                  weight_decay=1e-4, save_every=1000, log_every=100,
                  allow_nondeterministic=False, grad_accum_steps=1, spectral_weight=1.,
                  si_snr_weight=.001, mrstft_weight=0., music_weight=0., max_grad_norm=1.,
                  limit=0, keep_snrs='-5,0,5,10', checkpoint='', mode='train')
    if gate:
        values.update(steps=3, save_every=3, log_every=1,
                      batch_size=2 if device == 'cpu' else 12,
                      seconds=1. if device == 'cpu' else 3.)
    return SimpleNamespace(**values)


def refinement(args, torch, base, feature):
    base.configure(args.seed, True)
    out, device = Path(args.out_dir), torch.device(args.device)
    model = base.factory(args.arch, args.channels, args.blocks,
                         sample_rate=args.sample_rate, n_fft=args.n_fft).to(device)
    source = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(source['model'], strict=True)
    initial = base.state_hash(model.state_dict())
    if initial != source['model_sha256']:
        raise RuntimeError('Stage3 must strictly inherit its own stage2 endpoint')
    teacher = feature.load_teacher(device) if args.feature_weight else None
    base.configure(args.seed, True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    items = base.legacy.read_jsonl(args.manifest)
    provenance = base.provenance(args)
    provenance.update(initial_state_sha256=initial,
                      trainable_parameters=sum(p.numel() for p in model.parameters()),
                      teacher_checkpoint_sha256=feature.RECOGNIZER_SHA if teacher else None,
                      teacher_state_sha256=feature.RECOGNIZER_STATE if teacher else None,
                      sample_offset_steps=args.sample_offset_steps, optimizer_reset=True,
                      supplemental_source_sha256=base.sha_file(__file__))
    base.atomic_json(out / 'provenance.json', provenance)
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    history, started = [], time.monotonic()

    def save(name):
        value = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), args=vars(args),
                     history=history, provenance=provenance, model_sha256=base.state_hash(model.state_dict()),
                     rng={'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()
                          if args.device == 'cuda' else []})
        temporary = out / (name + '.tmp')
        torch.save(value, temporary)
        temporary.replace(out / name)

    with (out / 'loss_history.jsonl').open('x') as stream:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            offset = (args.sample_offset_steps + step) * args.batch_size
            pairs = [base.legacy.load_train_pair(items[(offset + i) % len(items)], args.sample_rate,
                     args.seconds, offset + i, device) for i in range(args.batch_size)]
            mixed, clean = [torch.stack([pair[k] for pair in pairs]) for k in (0, 1)]
            spectra = [torch.stack([base.legacy.complex_stft(w, n_fft=args.n_fft,
                       hop_length=args.hop_length) for w in waves]) for waves in (mixed, clean)]
            enhanced_spec = model(spectra[0]).separated_spec
            enhanced = torch.stack([base.legacy.complex_istft(s, length=mixed.shape[-1],
                       n_fft=args.n_fft, hop_length=args.hop_length) for s in enhanced_spec])
            spectral = base.legacy.spectral_consistency_loss(enhanced_spec, spectra[1])
            waveform = base.legacy.si_snr_loss(enhanced, clean)
            consistency = feature.feature_distance(teacher, enhanced, clean) if teacher else enhanced.new_zeros(())
            weight = feature.weight_at(step, args.feature_weight, args.feature_ramp_steps)
            loss = spectral + .001 * waveform + weight * consistency
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite loss')
            feature_gradient = None
            if teacher and step == 0:
                gradient, = torch.autograd.grad(consistency, enhanced, retain_graph=True)
                feature_gradient = float(gradient.norm().detach().cpu())
                if not 0 < feature_gradient < math.inf:
                    raise RuntimeError('Feature loss has no finite nonzero waveform gradient')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if teacher and any(p.grad is not None or p.requires_grad for p in teacher.parameters()):
                raise RuntimeError('Feature teacher is not frozen')
            row = dict(step=step, loss=float(loss.detach().cpu()), spec_loss=float(spectral.detach().cpu()),
                       si_snr_loss=float(waveform.detach().cpu()), feature_loss=float(consistency.detach().cpu()),
                       feature_weight=weight, grad_norm=float(norm.detach().cpu()), update_applied=True,
                       elapsed_seconds=time.monotonic() - started, effective_batch_size=args.batch_size)
            if feature_gradient is not None:
                row['feature_waveform_gradient_norm'] = feature_gradient
            if step in (0, 1, args.steps - 1):
                import hashlib
                digest = hashlib.sha256()
                for waves in (mixed, clean):
                    digest.update(waves.detach().cpu().numpy().tobytes())
                row['input_sha256'] = digest.hexdigest()
            history.append(row)
            if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                base.atomic_json(out / 'progress.json', {**row, 'steps_total': args.steps,
                    'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20 if args.device == 'cuda' else 0})
                print(json.dumps(row), flush=True)
            if (step + 1) % args.save_every == 0:
                save('checkpoint_step' + str(step + 1) + '.pt')
        if teacher and base.state_hash(teacher.state_dict()) != feature.RECOGNIZER_STATE:
            raise RuntimeError('Teacher state changed')
        save('model.pt')
    base.atomic_json(out / 'loss_history.json', history)
    base.atomic_json(out / 'completed.json', dict(steps=len(history), parameters_changed=True,
        model_sha256=base.state_hash(model.state_dict()), initial_state_sha256=initial,
        elapsed_seconds=time.monotonic() - started, teacher_unchanged=True))


def execute(args, stage, root=ROOT):
    previous, torch, base, feature = load_runtime(root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    base.atomic_json(out / 'claim.json', dict(args=vars(args), stage=stage, pid=os.getpid()))
    observation = {'actual_optimizer_calls': 0}
    original = torch.optim.AdamW.__init__
    from unittest.mock import patch

    def constructor(optimizer, *values, **kwargs):
        original(optimizer, *values, **kwargs)
        previous.observe_optimizer(optimizer, observation)
        def record(optimizer, positional, keywords):
            if observation['actual_optimizer_calls'] == 1 or observation['actual_optimizer_calls'] % 100 == 0:
                base.atomic_json(out / 'optimizer_observation.json', observation)
        optimizer.register_step_post_hook(record)

    with patch.object(torch.optim.AdamW, '__init__', constructor):
        (lambda a: refinement(a, torch, base, feature) if stage == 3 else base.train(a))(args)
    base.atomic_json(out / 'optimizer_observation.json', observation)
    checkpoint = torch.load(out / 'model.pt', map_location='cpu', weights_only=True)
    history = checkpoint['history']
    if len(history) != args.steps or observation['actual_optimizer_calls'] != args.steps:
        raise RuntimeError('Actual update budget differs')
    if not 0 < observation['first_optimizer_max_parameter_update'] < math.inf:
        raise RuntimeError('No real parameter update')
    for index, row in enumerate(history):
        if row['step'] != index or row['update_applied'] is not True:
            raise RuntimeError('Missing update')
        if any(not math.isfinite(row[k]) for k in ('loss', 'spec_loss', 'si_snr_loss', 'grad_norm')):
            raise RuntimeError('Nonfinite training history')
    expected_parameters = 113058 if args.arch == 'phase_lite' else 118146
    if checkpoint['provenance']['trainable_parameters'] != expected_parameters:
        raise RuntimeError('Unexpected parameter budget')
    previous.optimizer_steps(checkpoint['optimizer'], args.steps)
    previous.finite_tensors(checkpoint['model'], torch)
    previous.finite_tensors(checkpoint['optimizer'], torch)
    if base.state_hash(checkpoint['model']) != checkpoint['model_sha256']:
        raise RuntimeError('Checkpoint identity differs')
    if checkpoint['provenance']['manifest_sha256'] != base.sha_file(args.manifest):
        raise RuntimeError('Training manifest changed')
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in checkpoint['model'].values()):
        raise RuntimeError('Not FP32')
    numbered = out / ('checkpoint_step' + str(args.steps) + '.pt')
    if base.sha_file(numbered) != base.sha_file(out / 'model.pt'):
        # Serialization container names can differ even when all tensor contents agree.
        final = torch.load(numbered, map_location='cpu', weights_only=True)
        if base.object_hash(final) != base.object_hash(checkpoint):
            raise RuntimeError('Final numbered checkpoint differs')
    base.atomic_json(out / 'verified_training.json', dict(passed=True, steps=args.steps,
        model_sha256=checkpoint['model_sha256'], checkpoint=str(numbered),
        checkpoint_sha256=base.sha_file(numbered), **observation,
        parameters=expected_parameters, elapsed_seconds=history[-1]['elapsed_seconds'],
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device == 'cuda' else 0,
        gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--stage', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--arm', choices=ARCHES, required=True)
    parser.add_argument('--feature', action='store_true')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--init-checkpoint', default='')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--gate', action='store_true')
    options = parser.parse_args()
    execute(arguments(options.stage, options.seed, options.arm, options.feature,
        options.manifest, options.out_dir, options.init_checkpoint, options.device, options.gate),
        options.stage, options.root)


if __name__ == '__main__':
    main()
