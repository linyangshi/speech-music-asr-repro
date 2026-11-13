"""One-shot, immutable, serial supplemental campaign; no scheduled automation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/linyangshi/speech_music_asr_repro')
RUN = ROOT / 'runs/generic_supplement_20261101'
PYTHON = '/root/autodl-tmp/generic_env/bin/python'
SEEDS = (3407, 2026, 42, 1234, 5678)
ARMS = ('harmonic_fc', 'ordinary_fc', 'shuffled_fc', 'none_no_fc', 'none_fc', 'harmonic_no_fc')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if path.name == 'state.json':
        publish_progress(path.parent)


def publish_progress(run):
    """Reporting failures are visible but never invalidate scientific artifacts."""
    try:
        import generic_snapshot
        import generic_records
        observation = generic_snapshot.snapshot(Path(run))
        generic_records.publish(observation, Path(run)/'reports')
        shared = ROOT.parent/'speech_daily_report'
        shared.mkdir(exist_ok=True)
        with (shared/'2026-11-01.md').open('a') as stream:
            stream.write('\n'+generic_records.content(observation)+'\n')
    except Exception:
        with (Path(run)/'reporting_errors.log').open('a') as stream:
            stream.write(traceback.format_exc()+'\n')


def env(seed=3407, device='cuda'):
    return {**os.environ, 'TORCH_HOME': '/root/autodl-tmp/generic_public_data/torch',
            'PYTHONHASHSEED': str(seed), 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'CUDA_VISIBLE_DEVICES': '' if device == 'cpu' else '0',
            'PYTHONPATH': str(ROOT / 'scripts/generic_frozen_20261027/src')}


def source_identity():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py')) if not p.name.startswith('test_')}


def jobs(run=RUN):
    result = []
    for seed in SEEDS:
        prefix = 'seed' + str(seed)
        first = prefix + '_stage1'
        result.append(dict(tag=first, seed=seed, stage=1, arm='none', feature=False,
                           depends=None, steps=6000))
        for arm in ('harmonic', 'ordinary', 'shuffled', 'none'):
            second = prefix + '_stage2_' + arm
            result.append(dict(tag=second, seed=seed, stage=2, arm=arm, feature=False,
                               depends=first, steps=3000))
            for feature in ((False, True) if arm == 'none' else (True,)):
                tag = prefix + '_stage3_' + arm + ('_fc' if feature else '_no_fc')
                result.append(dict(tag=tag, seed=seed, stage=3, arm=arm, feature=feature,
                                   depends=second, steps=3000))
        result.append(dict(tag=prefix + '_stage3_harmonic_no_fc', seed=seed, stage=3,
                           arm='harmonic', feature=False, depends=prefix+'_stage2_harmonic', steps=3000))
    for job in result:
        job['out_dir'] = str(Path(run) / 'training' / job['tag'])
    return result


def training_command(job, manifest, parent='', device='cuda', gate=False):
    command = [PYTHON, '-B', '-u', str(HERE / 'generic_training.py'), '--root', str(ROOT),
               '--stage', str(job['stage']), '--seed', str(job['seed']), '--arm', job['arm'],
               '--manifest', str(manifest), '--out-dir', job['out_dir'], '--device', device]
    if job['feature']:
        command += ['--feature']
    if parent:
        command += ['--init-checkpoint', str(parent)]
    if gate:
        command += ['--gate']
    return command


def launch(command, log, seed=3407, device='cuda'):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=env(seed, device), stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def gates(run, manifest):
    spec = importlib.util.spec_from_file_location('generic_new_training', HERE/'generic_training.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous, torch, base, feature = module.load_runtime(ROOT)
    expected_source = 'd669cc02677bb7fd5f6f0d38bb9c2cea08cf884670e8aac278bd2833ea9a876b'
    old = ROOT / 'scripts/generic_supplement_20261031/generic_controller.py'
    old_spec = importlib.util.spec_from_file_location('generic_old_controller', old)
    old_module = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old_module)
    if old_module.source_identity()['source_bundle_sha256'] != expected_source:
        raise RuntimeError('Original frozen enhancer source drift')
    if sha(previous.FEATURE) != '4a598994df4fea5a7878ded82b80ae20829f7757f8da5758caaaf6d1a627d856':
        raise RuntimeError('Original frozen feature loss drift')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU required')
    other = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    if other.strip():
        raise RuntimeError('GPU already in use; will not end another process')
    result = {'passed': False, 'hostname': socket.gethostname(), 'devices': {}}
    # A complete dependency chain is repeated independently on CPU and GPU.
    configurations = ((1, 'none', False), (2, 'harmonic', False),
                      (3, 'harmonic', True), (2, 'none', False), (3, 'none', True),
                      (3, 'none', False))
    for device in ('cpu', 'cuda'):
        observations = {}
        for repetition in (0, 1):
            endpoints = {}
            for stage, arm, consistency in configurations:
                key = str(stage) + '_' + arm + '_' + str(int(consistency))
                output = Path(run)/'gates'/device/str(repetition)/key
                parent = endpoints.get('1_none_0') if stage == 2 else endpoints.get('2_'+arm+'_0') if stage == 3 else ''
                job = dict(stage=stage, arm=arm, feature=consistency, seed=3407, out_dir=str(output))
                launch(training_command(job, manifest, parent, device, True),
                       Path(run)/'logs'/('gate_'+device+'_'+str(repetition)+'_'+key+'.log'), device=device)
                endpoints[key] = str(output/'checkpoint_step3.pt')
                value = torch.load(output/'model.pt', map_location='cpu', weights_only=True)
                measurement = read(output/'verified_training.json')
                identity = {'model': base.state_hash(value['model']),
                            'optimizer': base.object_hash(value['optimizer']),
                            'rng': base.object_hash(value['rng']),
                            'history': [{k:v for k,v in row.items() if k != 'elapsed_seconds'} for row in value['history']]}
                if repetition == 0:
                    observations[key] = identity
                elif observations[key] != identity:
                    raise RuntimeError('Independent repeatability failure: '+device+' '+key)
                result['devices'].setdefault(device, {})[key] = measurement
                del value
        result['devices'][device]['independent_repeats_equal'] = True
    result['passed'] = True
    write(Path(run)/'evidence/gates.json', result)
    return result


def final_checkpoint(run, seed, arm):
    tag = 'seed'+str(seed)+'_stage3_'+arm
    return Path(run)/'training'/tag/'checkpoint_step3000.pt'


def evaluation_jobs(run, seed, *, supplemental=False):
    data = Path(run)/'data/manifests'
    result = []
    def add(tag, manifest, frontend, backend='base', checkpoint=None, profile=False):
        command = [PYTHON, '-B', '-u', str(HERE/'generic_evaluate.py'), '--root', str(ROOT),
                   '--frozen', str(ROOT/'scripts/generic_frozen_20261027'), '--manifest', str(manifest),
                   '--out-dir', str(Path(run)/'evaluation'/tag), '--backend', backend, '--front-end', frontend]
        if checkpoint:
            command += ['--checkpoint', str(checkpoint)]
        if profile:
            command += ['--profile']
        result.append(dict(tag=tag, command=command))
    for arm in ARMS:
        for split in ('dev', 'test'):
            add('new_seed'+str(seed)+'_'+arm+'_'+split, data/(split+'.jsonl'),
                'checkpoint', checkpoint=final_checkpoint(run, seed, arm))
    if not supplemental:
        return result
    for split in ('dev', 'test'):
        for frontend in ('mixed', 'clean', 'hdemucs'):
            add('new_'+frontend+'_'+split, data/(split+'.jsonl'), frontend)
        for arm in ARMS:
            add('clean_seed3407_'+arm+'_'+split, data/('clean_'+split+'.jsonl'),
                'checkpoint', checkpoint=final_checkpoint(run, 3407, arm))
    for backend in ('large', 'hubert'):
        for split in ('dev', 'test'):
            for frontend in ('mixed', 'clean'):
                add('new_'+backend+'_'+frontend+'_'+split, data/(split+'.jsonl'), frontend, backend)
            for arm in ('harmonic_fc', 'ordinary_fc', 'shuffled_fc'):
                add('new_'+backend+'_seed3407_'+arm+'_'+split, data/(split+'.jsonl'),
                    'checkpoint', backend, final_checkpoint(run, 3407, arm))
            old_manifest = ROOT/('data/manifests_'+split+'_clean_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl')
            for old_seed in (3407, 2026, 42):
                for arm in ('harmonic', 'ordinary', 'shuffled'):
                    checkpoint = ROOT/'runs/generic_supplement_20261031/training'/(
                        'seed'+str(old_seed)+'_stage3_'+arm)/'checkpoint_step3000.pt'
                    add('old_'+backend+'_seed'+str(old_seed)+'_'+arm+'_'+split,
                        old_manifest, 'checkpoint', backend, checkpoint)
    for frontend, checkpoint in (('checkpoint', final_checkpoint(run,3407,'harmonic_fc')),
                                 ('checkpoint', final_checkpoint(run,3407,'none_no_fc')),
                                 ('hdemucs', None)):
        tag = 'efficiency_'+(checkpoint.parent.name if checkpoint else frontend)
        add(tag, data/'dev.jsonl', frontend, checkpoint=checkpoint, profile=True)
    return result


def run_evaluations(items, state, run, protocol):
    for item in items:
        if item['tag'] in state['evaluations']:
            continue
        verify(protocol, run)
        state.update(status='evaluating', current=item['tag'], updated_at=time.time())
        write(Path(run)/'state.json', state)
        try:
            launch(item['command'], Path(run)/'logs'/(item['tag']+'.log'))
            path = Path(run)/'evaluation'/item['tag']/'summary.json'
            state['evaluations'][item['tag']] = dict(status='complete', summary=read(path))
        except Exception:
            # Preserve evidence and continue independent tasks, never retry a failed evaluation.
            state['evaluations'][item['tag']] = dict(status='failed', error=traceback.format_exc())
        write(Path(run)/'state.json', state)


def verify(protocol, run):
    if source_identity() != protocol['sources']:
        raise RuntimeError('Frozen campaign source changed')
    if sha(Path(run)/'protocol.json') != read(Path(run)/'protocol_lock.json')['sha256']:
        raise RuntimeError('Protocol changed')
    for name, identity in protocol['manifests'].items():
        if sha(identity['path']) != identity['sha256']:
            raise RuntimeError('Manifest changed: '+name)


def campaign(run=RUN):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    for name in ('evidence', 'logs', 'training', 'evaluation'):
        (run/name).mkdir()
    with (run/'controller.lock').open('x') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='preparing_data', current=None, jobs={}, evaluations={},
                     started_at=time.time(), updated_at=time.time(), hostname=socket.gethostname())
        write(run/'state.json', state)
        try:
            launch([PYTHON, '-B', '-u', str(HERE/'generic_data.py'), '--root', str(ROOT),
                    '--reference-inventory', str(ROOT/'scripts/generic_supplement_20261031/inventory.json'),
                    '--out-dir', str(run/'data')], run/'logs/data.log', device='cpu')
            report = read(run/'data/verification.json')
            if (report.get('passed') is not True or report.get('formal_training_allowed') is not True
                    or report.get('hostname') != socket.gethostname()):
                raise RuntimeError('Current-host full data verification failed')
            manifests = {p.stem: {'path': str(p), 'sha256': sha(p)}
                         for p in sorted((run/'data/manifests').glob('*.jsonl'))}
            if set(manifests) != {'train','dev','test','clean_dev','clean_test'}:
                raise RuntimeError('Incomplete new manifests')
            protocol = dict(schema=1, sources=source_identity(), seeds=list(SEEDS), jobs=jobs(run),
                manifests=manifests, data_verification_sha256=sha(run/'data/verification.json'),
                selection='fixed final-step endpoints; no test or dev selection; no optional stopping',
                total_steps_per_final_endpoint=12000, precision='FP32', batch=12, seconds=3,
                feature_teacher='WAV2VEC2_ASR_BASE_960H', feature_weight=.02, ramp_steps=500,
                clean_and_efficiency_seed=3407, cross_backend_new_seed=3407,
                cross_backend_old_seeds=[3407,2026,42],
                comparison='scratch ConvTasNet fixed speech output, 12000 updates, seed3407, effective_batch12=micro2*accum6; prefreeze batch12 capacity OOM preserved',
                statistical_plan='report all5 seed metrics; sample SD; paired seed differences; utterance/speaker bootstrap; no stop at p<.05',
                created_at=time.time(), hostname=socket.gethostname())
            write(run/'protocol.json', protocol)
            write(run/'protocol_lock.json', {'sha256':sha(run/'protocol.json')})
            state.update(status='gating', updated_at=time.time())
            write(run/'state.json', state)
            gates(run, manifests['train']['path'])
            state['gates_passed'] = True
            state['data_verified'] = True
            for seed in SEEDS:
                for job in protocol['jobs']:
                    if job['seed'] != seed:
                        continue
                    verify(protocol, run)
                    parent = ''
                    if job['depends']:
                        dep = next(j for j in protocol['jobs'] if j['tag'] == job['depends'])
                        parent = str(Path(dep['out_dir'])/('checkpoint_step'+str(dep['steps'])+'.pt'))
                        if state['jobs'].get(dep['tag'],{}).get('passed') is not True:
                            raise RuntimeError('Unverified dependency')
                    state.update(status='training', current=job['tag'], updated_at=time.time())
                    write(run/'state.json', state)
                    launch(training_command(job, manifests['train']['path'], parent),
                           run/'logs'/(job['tag']+'.log'), seed=seed)
                    verified = read(Path(job['out_dir'])/'verified_training.json')
                    if verified.get('passed') is not True or verified['steps'] != job['steps']:
                        raise RuntimeError('Training verification failed')
                    state['jobs'][job['tag']] = verified
                    write(run/'state.json', state)
                run_evaluations(evaluation_jobs(run, seed), state, run, protocol)
                if seed == 3407:
                    comparison(run, state, protocol)
                    extras = evaluation_jobs(run, seed, supplemental=True)[12:]
                    run_evaluations(extras, state, run, protocol)
            verify(protocol, run)
            try:
                launch([PYTHON, '-B', '-u', str(HERE/'generic_statistics.py'), '--run', str(run),
                        '--out-dir', str(run/'statistics')], run/'logs/statistics.log', device='cpu')
                state['statistics'] = {'status':'complete','path':str(run/'statistics')}
            except Exception:
                state['statistics'] = {'status':'failed','error':traceback.format_exc()}
            state.update(status='complete' if not any(x['status']=='failed' for x in state['evaluations'].values())
                         and not state.get('comparison_failure') and state['statistics']['status']=='complete'
                         else 'complete_with_failures', current=None,
                         updated_at=time.time())
            write(run/'summary.json', state)
            write(run/'state.json', state)
        except Exception:
            state.update(status='failed', failure=traceback.format_exc(), updated_at=time.time())
            write(run/'state.json', state)
            raise


def comparison(run, state, protocol):
    command = [PYTHON, '-B', '-u', str(HERE/'generic_comparison.py'), '--root', str(ROOT),
               '--manifest', protocol['manifests']['train']['path'], '--seed', '3407', '--device', 'cuda']
    try:
        verify(protocol, run)
        gate_out = run/'gates/comparison'
        launch(command+['--out-dir', str(gate_out), '--gate'], run/'logs/comparison_gate.log')
        out = run/'training/comparison_seed3407'
        state.update(status='training', current='comparison_seed3407', updated_at=time.time())
        write(run/'state.json', state)
        launch(command+['--out-dir', str(out), '--steps', '12000'],run/'logs/comparison_seed3407.log')
        state['comparison'] = read(out/'verified_training.json')
        if state['comparison'].get('passed') is not True or state['comparison'].get('steps') != 12000:
            raise RuntimeError('Comparison training verification failed')
        for split in ('dev','test'):
            command_eval = [PYTHON, '-B', '-u', str(HERE/'generic_evaluate.py'), '--root', str(ROOT),
                '--frozen', str(ROOT/'scripts/generic_frozen_20261027'),
                '--manifest', str(run/'data/manifests'/(split+'.jsonl')),
                '--front-end','convtasnet','--backend','base','--checkpoint',str(out/'model.pt'),
                '--out-dir',str(run/'evaluation'/('new_comparison_'+split))]
            run_evaluations([{'tag':'new_comparison_'+split,'command':command_eval}],state,run,protocol)
        command_eval[-1] = str(run/'evaluation/efficiency_comparison')
        command_eval[command_eval.index('--manifest')+1] = str(run/'data/manifests/dev.jsonl')
        run_evaluations([{'tag':'efficiency_comparison','command':command_eval+['--profile']}],state,run,protocol)
    except Exception:
        state['comparison_failure'] = traceback.format_exc()
        write(run/'state.json',state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    campaign(parser.parse_args().run)
