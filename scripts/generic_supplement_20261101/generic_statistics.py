"""Fixed five-seed statistics; never select endpoints or replace missing results.

CLI: --run RUN --out-dir OUT. OUT must not exist. Writes summary.json/report.md,
including diagnostics (exit 2) when required evidence is incomplete or invalid.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

SEEDS = (3407, 2026, 42, 1234, 5678)
ARMS = ('harmonic_fc', 'ordinary_fc', 'shuffled_fc', 'none_no_fc', 'none_fc', 'harmonic_no_fc')
SNRS = ('-5', '0', '5', '10')
REPLICATES = 2000
BOOTSTRAP_SEED = 20261101
IDENTITY = ('id', 'manifest_index', 'snr_db', 'ref', 'speech_sha256', 'mixture_sha256')
CONTRASTS = {
    'harmonic_vs_ordinary': {'harmonic_fc': 1, 'ordinary_fc': -1},
    'harmonic_vs_shuffled': {'harmonic_fc': 1, 'shuffled_fc': -1},
    'branch_at_no_fc': {'harmonic_no_fc': 1, 'none_no_fc': -1},
    'branch_at_fc': {'harmonic_fc': 1, 'none_fc': -1},
    'fc_at_none': {'none_fc': 1, 'none_no_fc': -1},
    'fc_at_harmonic': {'harmonic_fc': 1, 'harmonic_no_fc': -1},
    'interaction': {'harmonic_fc': 1, 'none_fc': -1, 'harmonic_no_fc': -1, 'none_no_fc': 1},
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixed_summary(values):
    values = [float(v) for v in values]
    require(len(values) == len(SEEDS) and all(math.isfinite(v) for v in values),
            'Mean/sample SD require all five fixed seeds, with finite values')
    return {'n': 5, 'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values)}


def exact_signflip(values):
    values = np.asarray(values, dtype=float)
    require(values.shape == (5,) and np.isfinite(values).all(), 'Signflip requires five paired seed differences')
    observed = abs(float(values.mean()))
    means = [abs(float(np.mean(values * signs)))
             for signs in itertools.product((-1, 1), repeat=5)]
    extreme = sum(v >= observed - 1e-12 for v in means)
    return {'p_two_sided': extreme / 32, 'permutations': 32, 'minimum_two_sided_p': .0625,
            'extreme_permutations': extreme, 'unit': 'paired training seed',
            'assumption': 'sign-exchangeability under the null; not utterance sampling uncertainty'}


def paired_seed_statistics(values):
    result = fixed_summary(values)
    result['exact_signflip'] = exact_signflip(values)
    try:
        from scipy import stats
    except ImportError:
        result['paired_t'] = {'status': 'unavailable', 'reason': 'SciPy not installed',
                              'ci95': None, 'p_two_sided': None, 'df': 4}
        return result
    if result['sample_sd'] == 0:
        result['paired_t'] = {'status': 'unavailable', 'reason': 'Zero between-seed sample variance',
                              'ci95': None, 'p_two_sided': None, 'df': 4}
    else:
        se = result['sample_sd'] / math.sqrt(5)
        t = result['mean'] / se
        half = float(stats.t.ppf(.975, 4)) * se
        result['paired_t'] = {'status': 'available', 'df': 4, 't': t,
                              'ci95': [result['mean'] - half, result['mean'] + half],
                              'p_two_sided': float(2 * stats.t.sf(abs(t), 4)),
                              'assumption': 'independent training seeds with approximately normal paired differences'}
    return result


def paired_rows(candidate, control):
    require(len(candidate) == len(control), 'Paired corpus lengths differ')
    require(len({row['id'] for row in candidate}) == len(candidate), 'Duplicate candidate ID')
    require(len({row['id'] for row in control}) == len(control), 'Duplicate control ID')
    for index, (a, b) in enumerate(zip(candidate, control)):
        for key in IDENTITY:
            require(a[key] == b[key], f'Pair mismatch at row {index}: {key}')
        require(a['words'] == b['words'], f'Pair word denominator mismatch at row {index}')


def aggregate(rows):
    require(bool(rows), 'Empty corpus')
    errors, words = sum(r['errors'] for r in rows), sum(r['words'] for r in rows)
    return {'errors': errors, 'words': words, 'num_items': len(rows), 'wer': errors / words,
            'wer_pct': 100 * errors / words,
            'si_snri': statistics.mean(r['si_snr_improvement'] for r in rows)}


def grouped(rows):
    return {'overall': aggregate(rows), 'by_snr': {
        snr: aggregate([r for r in rows if r['snr_db'] == snr]) for snr in SNRS}}


def manifest_entries(path):
    entries, seen = [], set()
    with Path(path).open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            identity = row['id']
            require(isinstance(identity, str) and identity not in seen, 'Invalid/duplicate manifest ID')
            seen.add(identity)
            snr = format(float(row['snr_db']), 'g')
            require(snr in SNRS and not row.get('clean') and row.get('music_audio'),
                    'Expected complete new mixed manifest with -5/0/5/10 dB only')
            ref = ' '.join(re.sub(r'[^A-Z ]+', ' ', row['text'].upper()).split())
            require(bool(ref), 'Empty manifest reference')
            speech_id = str(row.get('speech_id', identity.split('__', 1)[0]))
            require(re.fullmatch(r'\d+-\d+-\d+', speech_id) is not None,
                    'Cannot identify LibriSpeech speaker from speech_id: ' + speech_id)
            speaker = speech_id.split('-')[0]
            if 'speaker_id' in row:
                require(str(row['speaker_id']) == speaker, 'Explicit/derived speaker identity mismatch')
            entries.append({'id': identity, 'manifest_index': index, 'snr_db': snr,
                            'ref': ref, 'speaker': speaker})
    require({r['snr_db'] for r in entries} == set(SNRS), 'Manifest lacks a required SNR stratum')
    return entries


def evaluation_rows(directory, entries):
    summary, provenance = read(directory/'summary.json'), read(directory/'provenance.json')
    require(not (directory/'failure.json').exists(), 'Evaluation has failure.json')
    require(summary.get('mode') == 'evaluation' and summary.get('smoke') is False
            and summary.get('publication_metrics') is True and summary.get('clean_input') is False,
            'Evaluation must be full, mixed-input publication evidence')
    require(provenance.get('backend') == 'base' and provenance.get('frontend', {}).get('kind') == 'checkpoint',
            'Required endpoint is not checkpoint/base evaluation')
    require(bool(provenance.get('recognizer', {}).get('loaded_state_sha256')), 'Missing recognizer state identity')
    path = directory/'per_utterance.csv'
    require(sha(path) == summary['per_utterance_sha256'], 'CSV checksum mismatch')
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        needed = set(IDENTITY) | {'errors', 'words', 'hyp', 'si_snr_improvement'}
        require(needed <= set(reader.fieldnames or ()), 'Missing real evaluator CSV fields')
        rows = list(reader)
    require(len(rows) == len(entries), 'Incomplete full-manifest evaluation')
    for row, entry in zip(rows, entries):
        for key in ('errors', 'words', 'manifest_index'):
            require(re.fullmatch(r'\d+', row[key]) is not None, 'Invalid integer: ' + key)
            row[key] = int(row[key])
        row['snr_db'] = format(float(row['snr_db']), 'g')
        for key in ('id', 'manifest_index', 'snr_db', 'ref'):
            require(row[key] == entry[key], 'CSV/manifest mismatch: ' + key)
        require(row['words'] == len(row['ref'].split()) > 0, 'Invalid reference word count')
        for key in ('speech_sha256', 'mixture_sha256'):
            require(re.fullmatch(r'[0-9a-f]{64}', row[key]) is not None, 'Invalid input hash: ' + key)
        sid = ('substitutions', 'deletions', 'insertions')
        if any(key in row for key in sid):
            require(all(key in row and re.fullmatch(r'\d+', row[key]) for key in sid), 'Incomplete S/D/I')
            require(sum(int(row[key]) for key in sid) == row['errors'], 'S/D/I do not sum to errors')
        row['si_snr_improvement'] = float(row['si_snr_improvement'])
        require(math.isfinite(row['si_snr_improvement']), 'Nonfinite SI-SNRi')
        row['speaker'] = entry['speaker']
    metrics = grouped(rows)
    require(summary['num_items'] == len(rows), 'Summary item count mismatch')
    require(set(summary['by_snr']) == set(SNRS), 'Summary SNR coverage mismatch')
    for actual, recorded in [(metrics['overall'], summary['overall'])] + [
            (metrics['by_snr'][s], summary['by_snr'][s]) for s in SNRS]:
        for key, value in actual.items():
            require(isinstance(recorded.get(key), (int, float))
                    and math.isfinite(recorded[key])
                    and math.isclose(value, recorded[key], rel_tol=1e-10, abs_tol=1e-10),
                    'CSV/summary metric mismatch: ' + key)
    return rows, metrics, provenance, summary


def inventory(run, state):
    required = {f'new_seed{seed}_{arm}_{split}' for seed in SEEDS for arm in ARMS for split in ('dev', 'test')}
    records = state.get('evaluations', {})
    present = {p.name for p in (run/'evaluation').iterdir()} if (run/'evaluation').exists() else set()
    failures = [{'tag': tag, 'error': value.get('error', value.get('status'))}
                for tag, value in records.items() if value.get('status') == 'failed']
    for name in sorted(present):
        failure = run/'evaluation'/name/'failure.json'
        if failure.exists():
            failures.append({'tag': name, 'failure_file': str(failure), 'evidence': read(failure)})
    if state.get('failure'):
        failures.append({'tag': 'controller', 'error': state['failure']})
    if state.get('comparison_failure'):
        failures.append({'tag': 'comparison', 'error': state['comparison_failure']})
    arm_pattern = '(' + '|'.join(ARMS) + ')'
    extra_pattern = (r'new_(mixed|clean|hdemucs|comparison)_(dev|test)|clean_seed3407_' + arm_pattern
                     + r'_(dev|test)|new_(large|hubert)_(mixed|clean|seed3407_(harmonic_fc|ordinary_fc|shuffled_fc))_(dev|test)|'
                     r'old_(large|hubert)_seed(3407|2026|42)_(harmonic|ordinary|shuffled)_(dev|test)|'
                     r'efficiency_(seed3407_stage3_harmonic_fc|seed3407_stage3_none_no_fc|hdemucs|comparison)')
    extras = sorted((present | set(records)) - required)
    return {'required_final_systems': 30, 'required_dev_test_evaluations': 60,
            'missing_or_incomplete': sorted(tag for tag in required if tag not in present
                                          or records.get(tag, {}).get('status') != 'complete'),
            'failures': failures, 'extras': [{'tag': tag, 'status': records.get(tag, {}).get('status', 'untracked'),
                     'classification': 'supplemental' if re.fullmatch(extra_pattern, tag) else 'unknown',
                     'used_for_required_metrics': False} for tag in extras]}


def load_campaign(run):
    state, protocol = read(run/'state.json'), read(run/'protocol.json')
    info = inventory(run, state)
    issues, datasets, metrics, evidence = [], {}, {}, {}
    try:
        require(protocol['seeds'] == list(SEEDS), 'Protocol must use exactly the five fixed seeds in order')
        require(protocol['total_steps_per_final_endpoint'] == 12000, 'Endpoints must have 12000 steps')
        require(sha(run/'protocol.json') == read(run/'protocol_lock.json')['sha256'], 'Protocol lock mismatch')
        jobs = {j['tag']: j for j in protocol['jobs']}
        require(len(jobs) == len(protocol['jobs']), 'Duplicate job tags')
        finals = {f'seed{s}_stage3_{a}' for s in SEEDS for a in ARMS}
        require({j['tag'] for j in jobs.values() if j['stage'] == 3} == finals, 'Protocol final endpoints differ')
        for tag in sorted(finals):
            job, budget, stages, seen = jobs[tag], 0, [], set()
            expected_seed = job['seed']
            expected_arm = job['arm']
            require(tag == f'seed{expected_seed}_stage3_{expected_arm}' + ('_fc' if job['feature'] else '_no_fc'),
                    'Endpoint arm/feature mismatch: ' + tag)
            while job:
                require(job['tag'] not in seen and job['seed'] == expected_seed, 'Cyclic/cross-seed dependency')
                seen.add(job['tag'])
                stages.append(job['stage'])
                require(job['steps'] == (6000 if job['stage'] == 1 else 3000), 'Wrong per-stage budget')
                require(job['arm'] == ('none' if job['stage'] == 1 else expected_arm), 'Cross-arm dependency')
                require(not job['feature'] or job['stage'] == 3, 'FC before stage3')
                verified = state.get('jobs', {}).get(job['tag'], {})
                require(verified.get('passed') is True and verified.get('steps') == job['steps'],
                        'Unverified training endpoint/dependency: ' + job['tag'])
                budget += job['steps']
                job = jobs[job['depends']] if job['depends'] else None
            require(stages == [3, 2, 1] and budget == 12000, 'Wrong dependency budget: ' + tag)
    except (KeyError, ValueError, TypeError, OSError) as error:
        issues.append('protocol/training: ' + str(error))
    backend_states = set()
    for split in ('dev', 'test'):
        try:
            manifest = protocol['manifests'][split]
            path = Path(manifest['path'])
            require(sha(path) == manifest['sha256'], 'Manifest checksum mismatch: ' + split)
            entries = manifest_entries(path)
        except (OSError, KeyError, ValueError, TypeError) as error:
            issues.append(split + ' manifest: ' + str(error))
            continue
        datasets[split], metrics[split], evidence[split] = {}, {}, {}
        anchor = None
        for seed in SEEDS:
            datasets[split][seed], metrics[split][seed], evidence[split][seed] = {}, {}, {}
            for arm in ARMS:
                tag = f'new_seed{seed}_{arm}_{split}'
                if tag in info['missing_or_incomplete']:
                    continue
                try:
                    directory = run/'evaluation'/tag
                    rows, value, provenance, summary = evaluation_rows(directory, entries)
                    require(state['evaluations'][tag].get('summary') == summary, 'State/on-disk summary mismatch')
                    require(provenance['manifest_sha256'] == manifest['sha256'], 'Wrong manifest provenance')
                    checkpoint = provenance['frontend'].get('checkpoint', '')
                    require(Path(checkpoint).parent.name == f'seed{seed}_stage3_{arm}'
                            and Path(checkpoint).name == 'checkpoint_step3000.pt', 'Wrong final checkpoint identity')
                    backend_states.add(provenance['recognizer']['loaded_state_sha256'])
                    if anchor is not None:
                        paired_rows(rows, anchor)
                    else:
                        anchor = rows
                    datasets[split][seed][arm], metrics[split][seed][arm] = rows, value
                    evidence[split][seed][arm] = {'csv_sha256': summary['per_utterance_sha256'],
                                                'provenance_sha256': sha(directory/'provenance.json'),
                                                'summary_sha256': sha(directory/'summary.json')}
                except (OSError, KeyError, ValueError, TypeError) as error:
                    issues.append(tag + ': ' + str(error))
    if len(backend_states) != 1:
        issues.append('Required evaluations do not share one recognizer state')
    info['validation_errors'] = issues
    return datasets, metrics, evidence, info


def contrast_metrics(rates, quality):
    result = {}
    for name, terms in CONTRASTS.items():
        delta = sum(coef * rates[..., ARMS.index(arm)] for arm, coef in terms.items())
        si = sum(coef * quality[..., ARMS.index(arm)] for arm, coef in terms.items())
        rwr = None
        if name != 'interaction':
            control = next(arm for arm, coef in terms.items() if coef == -1)
            denominator = rates[..., ARMS.index(control)]
            rwr = np.divide(-delta, denominator, out=np.full_like(np.asarray(delta, dtype=float), np.nan),
                            where=denominator != 0)
        result[name] = {'wer_difference_pp': delta, 'si_snri_difference_db': si,
                        'relative_wer_reduction': rwr}
    return result


def ci(values):
    if values is None:
        return {'ci95': None, 'reason': 'Interaction has no single reference WER denominator'}
    values = np.asarray(values)
    valid = np.isfinite(values)
    if not valid.all():
        return {'ci95': None, 'reason': 'Zero reference errors in one or more bootstrap samples',
                'undefined_replicates': int((~valid).sum())}
    low, high = [float(v) for v in np.quantile(values, [.025, .975])]
    return {'ci95': [low, high], 'contains_zero': low <= 0 <= high}


def bootstrap(rows_by_arm, *, seed, split, stratum, unit):
    anchor = rows_by_arm[ARMS[0]]
    selected = [i for i, row in enumerate(anchor) if stratum == 'overall' or row['snr_db'] == stratum]
    groups = {}
    for i in selected:
        key = i if unit == 'utterance' else anchor[i]['speaker']
        groups.setdefault(key, []).append(i)
    require(unit in ('utterance', 'speaker') and bool(groups), 'Invalid bootstrap unit/empty group')
    # Keep corpus word denominators and utterance SI-SNRi denominators separate.
    blocks = []
    for indices in groups.values():
        blocks.append([sum(rows_by_arm[a][i]['errors'] for i in indices) for a in ARMS]
                      + [sum(anchor[i]['words'] for i in indices)]
                      + [sum(rows_by_arm[a][i]['si_snr_improvement'] for i in indices) for a in ARMS]
                      + [len(indices)])
    blocks = np.asarray(blocks, dtype=float)
    context = f'{seed}/{split}/{stratum}/{unit}'
    key = int.from_bytes(hashlib.sha256(context.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, key]))
    samples = []
    for start in range(0, REPLICATES, 32):
        picks = rng.integers(0, len(blocks), size=(min(32, REPLICATES-start), len(blocks)))
        samples.append(blocks[picks].sum(axis=1))
    totals = np.concatenate(samples)
    draws = contrast_metrics(100 * totals[:, :6] / totals[:, 6, None],
                             totals[:, 7:13] / totals[:, 13, None])
    return {name: {'unit': unit, 'blocks': len(groups), 'replicates': REPLICATES,
                   **{metric: ci(values) for metric, values in value.items()}}
            for name, value in draws.items()}


def build_report(run):
    run = Path(run).resolve()
    rows, per_seed, evidence, info = load_campaign(run)
    report = {'schema': 1, 'status': 'blocked', 'run': str(run), 'seeds': list(SEEDS), 'arms': list(ARMS),
              'generated_at': datetime.now(timezone.utc).isoformat(), 'inventory': info,
              'statistics_source_sha256': sha(__file__), 'metrics': None, 'contrasts': None,
              'rules': {'seed_rule': 'All 30 final endpoints / 60 base Dev-Test evaluations required; no optional stopping',
                        'wer': 'corpus sum(errors)/sum(reference words), not mean sentence WER',
                        'wer_difference': 'candidate minus control, percentage points; negative favors candidate',
                        'relative_wer_reduction': '(control WER - candidate WER)/control WER; fraction, positive is better',
                        'si_snri': 'utterance mean in dB; positive candidate-control difference is better',
                        'interaction': '(harmonic_fc - none_fc) - (harmonic_no_fc - none_no_fc)',
                        'bootstrap': 'Fixed-model sampling uncertainty, not training-seed uncertainty; percentile CI',
                        'bootstrap_replicates': REPLICATES, 'bootstrap_seed': BOOTSTRAP_SEED,
                        'bootstrap_streams': 'SHA256-keyed seed/split/stratum/unit substreams; same draw across all six arms',
                        'inference': 'Two-sided 95% intervals/p; unadjusted multiple comparisons; report every contrast/SNR',
                        'signflip': 'Exactly 32 paired-seed permutations; minimum two-sided p = 0.0625'}}
    if info['missing_or_incomplete'] or info['validation_errors']:
        return report
    report.update(status='complete', metrics={}, contrasts={}, evidence=evidence,
                  protocol_sha256=sha(run/'protocol.json'))
    for split in ('dev', 'test'):
        report['metrics'][split] = {}
        report['contrasts'][split] = {}
        for arm in ARMS:
            values = {str(s): per_seed[split][s][arm] for s in SEEDS}
            means = {}
            for stratum in ('overall', *SNRS):
                get = lambda s: (per_seed[split][s][arm]['overall'] if stratum == 'overall'
                                 else per_seed[split][s][arm]['by_snr'][stratum])
                means[stratum] = {m: fixed_summary([get(s)[m] for s in SEEDS]) for m in ('wer_pct', 'si_snri')}
            report['metrics'][split][arm] = {'per_seed': values, 'five_seed_summary': means}
        for name, terms in CONTRASTS.items():
            report['contrasts'][split][name] = {'linear_terms': terms, 'per_seed': {}, 'five_seed_summary': {}}
        for stratum in ('overall', *SNRS):
            for seed in SEEDS:
                metric = lambda a: (per_seed[split][seed][a]['overall'] if stratum == 'overall'
                                    else per_seed[split][seed][a]['by_snr'][stratum])
                point = contrast_metrics(np.asarray([metric(a)['wer_pct'] for a in ARMS]),
                                         np.asarray([metric(a)['si_snri'] for a in ARMS]))
                boot = {unit: bootstrap(rows[split][seed], seed=seed, split=split,
                                       stratum=stratum, unit=unit) for unit in ('utterance', 'speaker')}
                for name, value in point.items():
                    value = {k: float(v) if v is not None and math.isfinite(float(v)) else None for k, v in value.items()}
                    value['wer_gain_pp'] = -value['wer_difference_pp']
                    value['bootstrap'] = {u: b[name] for u, b in boot.items()}
                    report['contrasts'][split][name]['per_seed'].setdefault(str(seed), {})[stratum] = value
            for name, value in report['contrasts'][split].items():
                points = [value['per_seed'][str(s)][stratum] for s in SEEDS]
                rwrs = [p['relative_wer_reduction'] for p in points]
                value['five_seed_summary'][stratum] = {
                    'wer_difference_pp': paired_seed_statistics([p['wer_difference_pp'] for p in points]),
                    'wer_gain_pp': fixed_summary([p['wer_gain_pp'] for p in points]),
                    'si_snri_difference_db': fixed_summary([p['si_snri_difference_db'] for p in points]),
                    'relative_wer_reduction': fixed_summary(rwrs) if all(v is not None for v in rwrs) else None}
    return report


def fmt(value):
    return 'unavailable' if value is None else f'{value:.5f}'


def interval(value):
    return '[' + ', '.join(fmt(v) for v in value) + ']' if value is not None else 'unavailable'


def markdown(report):
    lines = ['# Fixed Five-Seed Supplemental Statistics', '', 'Status: ' + report['status'], '']
    lines += [f'- {key}: {value}' for key, value in report['rules'].items()]
    lines += ['', '## Evidence Diagnostics', '', '```json', json.dumps(report['inventory'], indent=2), '```', '']
    if report['status'] != 'complete':
        return '\n'.join(lines + ['No aggregate metrics were published: required evidence is incomplete or invalid.', ''])
    for split in ('dev', 'test'):
        lines += ['## ' + split.upper(), '', '### Corpus Metrics', '',
                  '| Arm | Stratum | Seed | WER (%) | SI-SNRi (dB) |', '|---|---|---|---:|---:|']
        for arm, item in report['metrics'][split].items():
            for stratum, summary in item['five_seed_summary'].items():
                for seed in SEEDS:
                    per = item['per_seed'][str(seed)]
                    point = per['overall'] if stratum == 'overall' else per['by_snr'][stratum]
                    lines.append(f"| {arm} | {stratum} | {seed} | {fmt(point['wer_pct'])} | {fmt(point['si_snri'])} |")
                text = lambda key: fmt(summary[key]['mean']) + ' +/- ' + fmt(summary[key]['sample_sd'])
                lines.append(f"| {arm} | {stratum} | all 5, mean +/- sample SD | {text('wer_pct')} | {text('si_snri')} |")
        lines += ['', '### Paired Training-Seed Effects', '',
                  '| Effect | Stratum | WER difference mean +/- SD (pp) | Paired t CI95 | t p | Exact signflip p | RWR mean (fraction) |',
                  '|---|---|---:|---|---:|---:|---:|']
        for name, item in report['contrasts'][split].items():
            for stratum, summary in item['five_seed_summary'].items():
                delta = summary['wer_difference_pp']
                t, rwr = delta['paired_t'], summary['relative_wer_reduction']
                lines.append(f"| {name} | {stratum} | {fmt(delta['mean'])} +/- {fmt(delta['sample_sd'])} | "
                             f"{interval(t['ci95'])} | {fmt(t['p_two_sided'])} | {fmt(delta['exact_signflip']['p_two_sided'])} | "
                             f"{fmt(rwr['mean'] if rwr else None)} |")
        lines += ['', '### Fixed-Model Paired Bootstrap', '',
                  'All differences use candidate minus control, including unfavorable results and intervals crossing zero.', '',
                  '| Effect | Stratum | Seed | WER difference (pp) | WER gain (pp) | RWR (fraction) | SI-SNRi difference (dB) | Utterance CI95 (pp) | Speaker-block CI95 (pp) |',
                  '|---|---|---|---:|---:|---:|---:|---|---|']
        for name, item in report['contrasts'][split].items():
            for seed in SEEDS:
                for stratum, value in item['per_seed'][str(seed)].items():
                    intervals = [interval(value['bootstrap'][u]['wer_difference_pp']['ci95']) for u in ('utterance', 'speaker')]
                    lines.append(f"| {name} | {stratum} | {seed} | {fmt(value['wer_difference_pp'])} | "
                                 f"{fmt(value['wer_gain_pp'])} | {fmt(value['relative_wer_reduction'])} | "
                                 f"{fmt(value['si_snri_difference_db'])} | {intervals[0]} | {intervals[1]} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        print('Refusing to overwrite existing statistics: ' + str(args.out_dir), file=sys.stderr)
        return 2
    try:
        report = build_report(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('Statistics evidence error: ' + str(error), file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (args.out_dir/'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    with (args.out_dir/'report.md').open('x', encoding='utf-8') as stream:
        stream.write(markdown(report))
    print(json.dumps({'status': report['status'], 'out_dir': str(args.out_dir)}))
    return 0 if report['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
