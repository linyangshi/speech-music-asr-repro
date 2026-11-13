from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generic_attribution as successor
from generic_attribution_records import publish_records


def rows():
    return [{'variant': name, 'tag': name, 'status': 'complete', 'dev': {'wer_pct': value},
             'verified': {'overall': {'wer_pct': value, 'words': 44096}}}
            for name, value in [('ordinary_late', 20.), ('harmonic_late', 19.9),
                                ('ordinary_mid', 19.8), ('harmonic_mid', 20.1)]]


class SuccessorProtocolTests(unittest.TestCase):
    def test_incomplete_predecessor_blocks_launch(self):
        with patch.object(successor.campaign, 'read_json', return_value={'status':'running','jobs':[]}):
            with self.assertRaises(RuntimeError):
                successor.check_predecessor()

    def test_common_depth_selected_from_ordinary_not_best_gap(self):
        result = successor.select_injection(rows())
        self.assertEqual(result['selected_injection'], 'mid')
        self.assertGreater(result['harmonic_minus_ordinary_pp'], 0)

    def test_tie_selects_late(self):
        r = rows()
        r[2]['verified']['overall']['wer_pct'] = 20.
        self.assertEqual(successor.select_injection(r)['selected_injection'], 'late')

    def test_incomplete_unaudited_nan_duplicate_rejected(self):
        for change in ('status', 'audit', 'nan', 'duplicate'):
            r = rows()
            if change == 'status': r[0]['status'] = 'running'
            elif change == 'audit': r[0]['verified'] = None
            elif change == 'nan': r[0]['verified']['overall']['wer_pct'] = float('nan')
            else: r[0]['variant'] = r[1]['variant']
            with self.assertRaises(ValueError):
                successor.select_injection(r)

    def test_only_two_matched_tasks_no_test_and_no_new_parent(self):
        successor.configure(successor.select_injection(rows()))
        jobs = successor.queue.build_jobs()
        self.assertEqual(len(jobs), 3)
        for previous, job in zip(jobs, jobs[1:]):
            self.assertEqual(job['seed'], 3407)
            self.assertEqual(job['init_checkpoint'], successor.campaign.PARENT)
            self.assertEqual(job['depends'], [previous['tag']])
            phases = successor.queue.commands(job)
            self.assertEqual([phase for phase, cmd in phases], ['train', 'dev_words', 'verify_dev'])
            cmd = phases[0][1]
            for key, value in [('--steps','3000'),('--batch-size','12'),('--seconds','3'),('--lr','3e-5'),('--music-weight','0.02')]:
                self.assertEqual(cmd[cmd.index(key)+1], value)
            self.assertTrue(all('test' not in arg for _, command in phases for arg in command))
            self.assertTrue(all('asr' not in Path(command[2]).name.lower() for _, command in phases if command[1] == '-u'))
        self.assertEqual(len(successor.queue.commands(jobs[0])), 6)
        self.assertEqual(successor.queue.__file__, successor.__file__)

    def test_waiting_records_not_results_preserve_history_and_idempotent(self):
        snapshot = {'captured_at':'2026-10-24T15:00:00+08:00',
                    'protocol':{**successor.BASE_PROTOCOL,'source_bundle_sha256':'frozen'},
                    'state':{'status':'waiting_predecessor','jobs':[]}, 'runs':{}, 'gates':{},
                    'summary':{'test_evaluated':False, 'results':[
                        {'variant':v,'tag':v,'status':'waiting_predecessor','dev':None} for v in ('ordinary','harmonic')]}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            md = p/'背景音乐语音识别方法实验.md'
            md.write_text('# Report\nKEEP unfavorable earlier results\n')
            md.with_suffix('.html').write_text('<html><body>KEEP unfavorable earlier results</body></html>')
            publish_records(snapshot,p)
            first = (p/'2026-10-24_实验日报.md').read_text()
            snapshot['captured_at'] = '2026-10-24T15:01:00+08:00'
            publish_records(snapshot,p)
            self.assertEqual(first, (p/'2026-10-24_实验日报.md').read_text())
            self.assertIn('KEEP unfavorable',md.read_text())
            self.assertIn('待完成',md.read_text())
            self.assertIn('尚未正式开训',md.read_text())
            self.assertIn('BCE权重固定0.02',md.read_text())
            self.assertIn('<table>',md.with_suffix('.html').read_text())


if __name__ == '__main__':
    unittest.main()
