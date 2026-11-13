import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class ProtocolTests(unittest.TestCase):
    def test_five_seeds_six_final_arms_and_equal_budgets(self):
        controller = module('generic_controller')
        graph = controller.jobs(Path('/example'))
        self.assertEqual(len(graph), 55)
        lookup = {j['tag']:j for j in graph}
        self.assertEqual(len(lookup),55)
        for seed in controller.SEEDS:
            finals = [j for j in graph if j['stage']==3 and j['seed']==seed]
            self.assertEqual(len(finals),6)
            for job in finals:
                steps = 0
                while job:
                    steps += job['steps']
                    job = lookup[job['depends']] if job['depends'] else None
                self.assertEqual(steps,12000)

    def test_optional_feature_only_in_stage3(self):
        training = module('generic_training')
        with self.assertRaises(ValueError):
            training.arguments(2,3407,'harmonic',True,'m','o','parent')
        for arm in training.ARCHES:
            for feature in (False,True):
                args = training.arguments(3,3407,arm,feature,'m','o','parent')
                self.assertEqual(args.sample_offset_steps,3000)
                self.assertEqual(args.steps,3000)
                self.assertEqual(args.lr,1e-5)
                self.assertEqual(args.feature_weight,.02 if feature else 0)
                self.assertEqual(args.batch_size,12)

    def test_no_formal_cpu_fallback(self):
        training = module('generic_training')
        with self.assertRaises(ValueError):
            training.arguments(1,3407,'none',False,'m','o',device='cpu')

    def test_each_old_backend_has_all_three_seeds_and_controls(self):
        controller = module('generic_controller')
        rows = controller.evaluation_jobs(Path('/example'),3407,supplemental=True)
        old = [r for r in rows if r['tag'].startswith('old_')]
        self.assertEqual(len(old),36)
        self.assertTrue(all('--checkpoint' in row['command'] for row in old))
        tags = [row['tag'] for row in rows]
        self.assertEqual(len(tags),len(set(tags)))

    def test_comparison_profile_uses_same_dev_manifest(self):
        controller = module('generic_controller')
        commands = []
        with patch.object(controller, 'verify'), patch.object(controller, 'launch'), \
             patch.object(controller, 'write'), \
             patch.object(controller, 'read', return_value={'passed':True, 'steps':12000}), \
             patch.object(controller, 'run_evaluations', side_effect=lambda items,*rest: commands.extend(items)):
            controller.comparison(Path('/example'), {}, {'manifests':{'train':{'path':'train.jsonl'}}})
        profile = next(row for row in commands if row['tag']=='efficiency_comparison')['command']
        self.assertEqual(profile[profile.index('--manifest')+1], '/example/data/manifests/dev.jsonl')


if __name__ == '__main__':
    unittest.main()
