import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('generic_records', Path(__file__).with_name('generic_records.py'))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RecordsTests(unittest.TestCase):
    def snapshot(self):
        return {'captured_at':1793520000, 'protocol':{'seeds':[3407,2026,42,1234,5678]},
                'state':{'status':'evaluating','jobs':{},'evaluations':{
                    'new_hdemucs_test':{'status':'complete','summary':{'overall':{'wer_pct':18.25}}},
                    'new_seed3407_harmonic_fc_test':{'status':'complete','summary':{'overall':{'wer_pct':18.5}}},
                    'new_seed3407_harmonic_fc_dev':{'status':'complete','summary':{'overall':{'wer_pct':19.0}}}}}}

    def test_partial_metrics_and_external_comparison_are_visible(self):
        result=MODULE.content(self.snapshot())
        self.assertIn('3407: Dev 19.0000% / Test 18.5000%',result)
        self.assertIn('| HDemucs vocals | 待完成 | 18.2500% |',result)
        self.assertIn('1/5',result)
        self.assertNotIn('±',result)

    def test_main_history_is_preserved_and_latest_section_not_duplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            main=Path(directory)/'背景音乐语音识别方法实验.md'
            main.write_text('# Report\n\nHistorical table: 19.104%\n')
            MODULE.publish(self.snapshot(),directory)
            MODULE.publish(self.snapshot(),directory)
            result=main.read_text()
            self.assertIn('Historical table: 19.104%',result)
            self.assertEqual(result.count(MODULE.START),1)
            self.assertTrue(main.with_suffix('.html').is_file())


if __name__=='__main__':
    unittest.main()
