"""Torch/network-free fixtures matching the real controller/evaluator schema."""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).parent


def module(name):
    spec = importlib.util.spec_from_file_location('stats_test_' + name, HERE/(name + '.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


stats = module('generic_statistics')
evaluate = module('generic_evaluate')
controller = module('generic_controller')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(run):
    state = {'evaluations': {}, 'jobs': {}}
    jobs = controller.jobs(run)
    for job in jobs:
        state['jobs'][job['tag']] = {'passed': True, 'steps': job['steps']}
    protocol = {'seeds': list(stats.SEEDS), 'total_steps_per_final_endpoint': 12000,
                'jobs': jobs, 'manifests': {}}
    for split in ('dev', 'test'):
        entries = []
        for i in range(8):
            speaker = 100 + i // 2
            entries.append({'id': f'{speaker}-10-{i}__music__snr{stats.SNRS[i % 4]}',
                            'speech_id': f'{speaker}-10-{i}', 'text': 'A B C D ' * (i + 1),
                            'speech_audio': '/audio/speech', 'music_audio': '/audio/music',
                            'snr_db': float(stats.SNRS[i % 4])})
        manifest = run/'data/manifests'/(split+'.jsonl')
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text('\n'.join(json.dumps(r) for r in entries)+'\n')
        protocol['manifests'][split] = {'path': str(manifest), 'sha256': stats.sha(manifest)}
        for seed_index, seed in enumerate(stats.SEEDS):
            for arm_index, arm in enumerate(stats.ARMS):
                tag = f'new_seed{seed}_{arm}_{split}'
                directory = run/'evaluation'/tag
                directory.mkdir(parents=True)
                rows = []
                for i, entry in enumerate(entries):
                    # The first seed deliberately has an unfavorable harmonic contrast.
                    errors = (arm_index + seed_index + i) % 4
                    row = {'id': entry['id'], 'manifest_index': i, 'snr_db': stats.SNRS[i % 4],
                           'ref': entry['text'].strip(), 'hyp': 'A', 'errors': errors,
                           'words': len(entry['text'].split()), 'substitutions': errors,
                           'deletions': 0, 'insertions': 0, 'num_samples': 16000,
                           'speech_sha256': f'{i:064x}', 'mixture_sha256': f'{i+1000:064x}',
                           'enhanced_sha256': 'e'*64, 'si_snr_improvement': i + arm_index / 10}
                    rows.append(row)
                csv_path = directory/'per_utterance.csv'
                with csv_path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                summary = dict(mode='evaluation', smoke=False, publication_metrics=True,
                               clean_input=False, num_items=len(rows), **evaluate.aggregate(rows),
                               per_utterance_sha256=stats.sha(csv_path))
                write(directory/'summary.json', summary)
                write(directory/'provenance.json', {'backend': 'base', 'manifest_sha256': stats.sha(manifest),
                      'recognizer': {'loaded_state_sha256': 'f'*64}, 'frontend': {'kind': 'checkpoint',
                      'checkpoint': str(run/'training'/f'seed{seed}_stage3_{arm}'/'checkpoint_step3000.pt')}})
                state['evaluations'][tag] = {'status': 'complete', 'summary': summary}
    write(run/'state.json', state)
    write(run/'protocol.json', protocol)
    write(run/'protocol_lock.json', {'sha256': stats.sha(run/'protocol.json')})
    return state


class StatisticsTests(unittest.TestCase):
    def test_five_seed_mean_sample_sd_and_signflip(self):
        self.assertEqual(stats.fixed_summary([1, 2, 3, 4, 5])['mean'], 3)
        self.assertAlmostEqual(stats.fixed_summary([1, 2, 3, 4, 5])['sample_sd'], 2.5**.5)
        with self.assertRaises(ValueError):
            stats.fixed_summary([1, 2, 3])
        self.assertEqual(stats.exact_signflip([-1, -2, -3, -4, -5])['p_two_sided'], .0625)
        self.assertEqual(stats.exact_signflip([0]*5)['p_two_sided'], 1)
        self.assertEqual(stats.exact_signflip([1, -1, 0, 0, 0])['p_two_sided'], 1)

    def test_scipy_optional_does_not_invent_p(self):
        with patch.dict(sys.modules, {'scipy': None}):
            value = stats.paired_seed_statistics([1, 2, 3, 4, 5])
        self.assertEqual(value['paired_t']['status'], 'unavailable')
        self.assertIsNone(value['paired_t']['ci95'])
        self.assertIsNone(value['paired_t']['p_two_sided'])

    def test_real_scipy_paired_t_when_available(self):
        try:
            from scipy import stats as scipy_stats
        except ImportError:
            self.skipTest('SciPy is optional locally; remote environment supplies SciPy 1.13.1')
        differences = [-.1, -.2, .05, -.3, -.15]
        value = stats.paired_seed_statistics(differences)
        expected = scipy_stats.ttest_1samp(differences, 0)
        self.assertAlmostEqual(value['paired_t']['t'], expected.statistic)
        self.assertAlmostEqual(value['paired_t']['p_two_sided'], expected.pvalue)
        expected_ci = expected.confidence_interval(.95)
        self.assertAlmostEqual(value['paired_t']['ci95'][0], expected_ci.low)
        self.assertAlmostEqual(value['paired_t']['ci95'][1], expected_ci.high)

    def test_identical_arms_bootstrap_zero_ci(self):
        rows = [dict(id=str(i), errors=i % 2, words=i + 1, speaker=str(i // 2),
                     si_snr_improvement=i / 10, snr_db=stats.SNRS[i % 4]) for i in range(8)]
        result = stats.bootstrap({a: rows for a in stats.ARMS}, seed=3407, split='test',
                                 stratum='overall', unit='speaker')
        for effect in result.values():
            self.assertEqual(effect['wer_difference_pp']['ci95'], [0., 0.])
            self.assertTrue(effect['wer_difference_pp']['contains_zero'])

    def test_all_identity_fields_and_order_rejected(self):
        a = dict(id='a', manifest_index=0, snr_db='0', ref='A', words=1,
                 speech_sha256='s', mixture_sha256='m')
        stats.paired_rows([a], [a])
        for key in stats.IDENTITY:
            with self.subTest(key=key), self.assertRaises(ValueError):
                stats.paired_rows([a], [{**a, key: 'different'}])
        b = {**a, 'id': 'b'}
        with self.assertRaises(ValueError):
            stats.paired_rows([a, b], [b, a])

    def test_corpus_weighting_and_interaction_sign(self):
        rows = [{'errors': 1, 'words': 1, 'si_snr_improvement': 0},
                {'errors': 0, 'words': 9, 'si_snr_improvement': 2}]
        self.assertEqual(stats.aggregate(rows)['wer_pct'], 10)
        self.assertEqual(stats.aggregate(rows)['si_snri'], 1)
        result = stats.contrast_metrics(stats.np.array([10., 12., 9., 20., 18., 15.]), stats.np.zeros(6))
        self.assertEqual(float(result['harmonic_vs_ordinary']['wer_difference_pp']), -2)
        self.assertAlmostEqual(float(result['harmonic_vs_ordinary']['relative_wer_reduction']), 1/6)
        self.assertEqual(float(result['interaction']['wer_difference_pp']), -3)
        self.assertEqual(float(result['harmonic_vs_shuffled']['wer_difference_pp']), 1)
        self.assertIsNone(result['interaction']['relative_wer_reduction'])

    def test_complete_real_schema_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            fixture(run)
            report = stats.build_report(run)
            self.assertEqual(report['status'], 'complete', report['inventory'])
            self.assertEqual(len(report['metrics']['test']), 6)
            self.assertEqual(set(report['contrasts']['test']), set(stats.CONTRASTS))
            point = report['contrasts']['test']['harmonic_vs_ordinary']['per_seed']['3407']['overall']
            for unit in ('utterance', 'speaker'):
                self.assertEqual(point['bootstrap'][unit]['replicates'], 2000)
                self.assertEqual(len(point['bootstrap'][unit]['wer_difference_pp']['ci95']), 2)
            self.assertEqual(point['bootstrap']['speaker']['blocks'], 4)
            self.assertEqual(point['bootstrap']['utterance']['blocks'], 8)
            self.assertIn('contains_zero', point['bootstrap']['speaker']['wer_difference_pp'])
            first = report['metrics']['test']['harmonic_fc']['per_seed']['3407']['overall']
            self.assertAlmostEqual(first['wer_pct'], 100*first['errors']/first['words'])
            stats.json.dumps(report, allow_nan=False)
            self.assertIn('Speaker-block CI95', stats.markdown(report))
            rows = stats.load_campaign(run)[0]['test'][3407]
            a = stats.bootstrap(rows, seed=3407, split='test', stratum='overall', unit='speaker')
            b = stats.bootstrap(rows, seed=3407, split='test', stratum='overall', unit='speaker')
            self.assertEqual(a, b)

    def test_incomplete_or_failed_cannot_publish_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            state = fixture(run)
            del state['evaluations']['new_seed5678_harmonic_fc_test']
            state['evaluations']['mystery'] = {'status': 'failed', 'error': 'bad extra'}
            write(run/'state.json', state)
            report = stats.build_report(run)
            self.assertEqual(report['status'], 'blocked')
            self.assertIsNone(report['metrics'])
            self.assertIsNone(report['contrasts'])
            self.assertEqual(report['inventory']['extras'][0]['classification'], 'unknown')
            self.assertEqual(report['inventory']['failures'][0]['error'], 'bad extra')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(stats.main(['--run', str(run), '--out-dir', str(Path(tmp)/'out')]), 2)
            self.assertTrue((Path(tmp)/'out/report.md').exists())

    def test_tampering_and_smoke_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            state = fixture(run)
            tag = 'new_seed3407_harmonic_fc_test'
            path = run/'evaluation'/tag/'per_utterance.csv'
            path.write_text(path.read_text().replace('A B C D', 'X B C D', 1))
            report = stats.build_report(run)
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('CSV checksum', ' '.join(report['inventory']['validation_errors']))
            state['evaluations'][tag]['summary']['smoke'] = True
            write(run/'evaluation'/tag/'summary.json', state['evaluations'][tag]['summary'])
            write(run/'state.json', state)
            self.assertEqual(stats.build_report(run)['status'], 'blocked')

    def test_pair_audio_identity_rejected_even_with_refreshed_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'run'
            state = fixture(run)
            tag = 'new_seed2026_ordinary_fc_test'
            path = run/'evaluation'/tag/'per_utterance.csv'
            with path.open(newline='') as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            rows[0]['mixture_sha256'] = 'a'*64
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            state['evaluations'][tag]['summary']['per_utterance_sha256'] = stats.sha(path)
            write(run/'evaluation'/tag/'summary.json', state['evaluations'][tag]['summary'])
            write(run/'state.json', state)
            report = stats.build_report(run)
            self.assertEqual(report['status'], 'blocked')
            self.assertIn('mixture_sha256', ' '.join(report['inventory']['validation_errors']))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'out'
            out.mkdir()
            sentinel = out/'summary.json'
            sentinel.write_text('original')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(stats.main(['--run', str(Path(tmp)/'missing'), '--out-dir', str(out)]), 2)
            self.assertEqual(sentinel.read_text(), 'original')


if __name__ == '__main__':
    unittest.main()
