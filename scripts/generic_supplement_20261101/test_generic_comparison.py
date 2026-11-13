import importlib.util
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('comparison_test_subject', HERE/'generic_comparison.py')
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


class Waves:
    """Small tensor stand-in for fixed-source loss tests without torch/numpy."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __sub__(self, other):
        return Waves([[a-b for a, b in zip(x, y)] for x, y in zip(self.rows, other.rows)])


class Outputs:
    def __init__(self, sources):
        self.sources = sources
        self.shape = (sources[0].shape[0], len(sources), sources[0].shape[1])

    def __getitem__(self, key):
        batch, source, time = key
        if batch != slice(None) or time != slice(None):
            raise AssertionError('Unexpected loss slicing')
        return self.sources[source]


def negative_si_snr(estimate, target):
    values = []
    for est, ref in zip(estimate.rows, target.rows):
        est = [x-sum(est)/len(est) for x in est]
        ref = [x-sum(ref)/len(ref) for x in ref]
        factor = sum(a*b for a, b in zip(est, ref))/max(sum(x*x for x in ref), 1e-8)
        projection = [factor*x for x in ref]
        ratio = sum(x*x for x in projection)/max(sum((a-b)**2 for a, b in zip(est, projection)), 1e-8)
        values.append(-10*math.log10(max(ratio, 1e-8)))
    return sum(values)/len(values)


class ProtocolTests(unittest.TestCase):
    def test_formal_settings_and_no_cpu_fallback(self):
        args = comparison.arguments('/r', '/m', '/o')
        self.assertEqual((args.steps, args.batch_size, args.seconds, args.sample_rate), (12000, 12, 3., 16000))
        self.assertEqual(args.precision, 'FP32')
        self.assertEqual((args.effective_batch_size, args.micro_batch_size, args.grad_accum_steps), (12, 2, 6))
        self.assertFalse(args.pretrained)
        self.assertEqual(args.num_sources, 2)
        self.assertEqual(args.speech_output_index, 0)
        self.assertEqual(args.init_checkpoint, '')
        self.assertFalse(args.allow_nondeterministic)
        with self.assertRaises(ValueError):
            comparison.arguments('/r', '/m', '/o', device='cpu')
        for steps in (0, 3, 6000, 11999, 12001):
            with self.assertRaises(ValueError):
                comparison.arguments('/r', '/m', '/o', steps=steps)

    def test_gate_uses_three_updates_and_device_specific_shape(self):
        for device, batch, seconds in (('cpu', 2, 1.), ('cuda', 12, 3.)):
            args = comparison.arguments('/r', '/m', '/o', device=device, gate=True)
            self.assertEqual((args.steps, args.batch_size, args.seconds), (3, batch, seconds))
            self.assertEqual((args.effective_batch_size, args.micro_batch_size, args.grad_accum_steps),
                             (batch, 2, batch//2))
            self.assertTrue(args.gate)
        with self.assertRaises(ValueError):
            comparison.arguments('/r', '/m', '/o', gate=True, steps=30)

    def test_cli_gate_without_steps_converts_default_12000_to_three(self):
        for device, batch, seconds in (('cpu', 2, 1.), ('cuda', 12, 3.)):
            argv = ['generic_comparison.py', '--root', '/r', '--manifest', '/m',
                    '--out-dir', '/o', '--seed', '3407', '--device', device, '--gate']
            with patch('sys.argv', argv), patch('builtins.print'), \
                    patch.object(comparison, 'execute', return_value={}) as execute:
                comparison.main()
            args = execute.call_args.args[0]
            self.assertEqual((args.steps, args.batch_size, args.seconds), (3, batch, seconds))
            self.assertEqual(args.grad_accum_steps, batch//2)

    def test_sampling_reset_offset_and_lr_boundaries(self):
        expected = ((0, 1, 0, 1e-4, True, 0), (5999, 1, 5999, 1e-4, False, 71988),
                    (6000, 2, 0, 3e-5, True, 0), (8999, 2, 2999, 3e-5, False, 35988),
                    (9000, 3, 0, 1e-5, True, 36000), (11999, 3, 2999, 1e-5, False, 71988))
        for step, stage, local, lr, reset, sample in expected:
            self.assertEqual(comparison.update_plan(step), dict(stage=stage, stage_step=local,
                lr=lr, optimizer_reset=reset, sample_start=sample))
        for step in (-1, 12000):
            with self.assertRaises(ValueError):
                comparison.update_plan(step)

    def test_all_12000_samples_match_parent_stage_local_loop(self):
        for start, stop, _, offset in comparison.STAGES:
            for local in range(stop-start):
                plan = comparison.update_plan(start+local)
                self.assertEqual(plan['sample_start'], (offset+local)*12)
                chunks = comparison.microbatch_indices(start+local)
                self.assertEqual(len(chunks), 6)
                self.assertTrue(all(len(chunk) == 2 for chunk in chunks))
                self.assertEqual([i for chunk in chunks for i in chunk],
                                 list(range((offset+local)*12, (offset+local+1)*12)))
        self.assertEqual([s for s in range(12000) if comparison.update_plan(s)['optimizer_reset']], [0, 6000, 9000])
        with self.assertRaises(ValueError):
            comparison.microbatch_indices(0, 12, 5)

    def test_music_is_mixture_minus_clean_and_sources_are_not_permuted(self):
        speech = Waves([[1., 0., -1., 0.]])
        mixed = Waves([[1., 2., -1., -2.]])
        music = mixed-speech
        correct, a, b = comparison.fixed_order_loss(Outputs([speech, music]), mixed, speech, negative_si_snr)
        swapped, _, _ = comparison.fixed_order_loss(Outputs([music, speech]), mixed, speech, negative_si_snr)
        self.assertAlmostEqual(correct, (a+b)/2)
        self.assertLess(correct, -70)
        self.assertGreater(swapped, 70)
        calls = []

        def observe(est, target):
            calls.append(target.rows)
            return 2. if len(calls) == 1 else 6.

        self.assertEqual(comparison.fixed_order_loss(Outputs([speech, music]), mixed, speech, observe), (4., 2., 6.))
        self.assertEqual(calls, [speech.rows, music.rows])
        with self.assertRaises(ValueError):
            comparison.fixed_order_loss(Outputs([speech]), mixed, speech, observe)

    def test_history_rejects_budget_drift_nonfinite_and_fake_update(self):
        args = comparison.arguments('/r', '/m', '/o', device='cpu', gate=True)
        rows = [dict(step=i, **comparison.update_plan(i, 2), loss=2., speech_si_snr_loss=1.,
            music_si_snr_loss=3., grad_norm=1., update_applied=True, step_seconds=.1,
            samples_consumed=2, microbatch_calls=1, effective_batch_size=2,
            micro_batch_size=2, grad_accum_steps=1, sample_indices=list(range(i*2, (i+1)*2)),
            elapsed_seconds=(i+1)*.1, cuda_seconds=0., input_sha256='input') for i in range(3)]
        observation = dict(actual_optimizer_calls=3, optimizer_reset_steps=[0],
                           actual_backward_calls=3, actual_samples_consumed=6,
                           first_optimizer_max_parameter_update=.01)
        comparison.validate_history(rows, args, observation)
        for key, value in (('loss', math.nan), ('lr', .01), ('sample_start', 9),
                           ('update_applied', False), ('grad_norm', math.inf), ('input_sha256', None),
                           ('sample_indices', [0, 0]), ('samples_consumed', 12),
                           ('microbatch_calls', 6), ('grad_accum_steps', 6)):
            mutated = [dict(row) for row in rows]
            mutated[0][key] = value
            with self.assertRaises(RuntimeError):
                comparison.validate_history(mutated, args, observation)
        for change in ({'actual_optimizer_calls': 2}, {'optimizer_reset_steps': []},
                       {'first_optimizer_max_parameter_update': 0},
                       {'actual_backward_calls': 18}, {'actual_samples_consumed': 36}):
            with self.assertRaises(RuntimeError):
                comparison.validate_history(rows, args, dict(observation, **change))

    def test_existing_output_is_never_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            args = comparison.arguments('/r', '/m', directory)
            with patch.object(comparison, 'load_runtime') as runtime:
                with self.assertRaises(FileExistsError):
                    comparison.execute(args)
                runtime.assert_not_called()

    def test_failure_is_preserved_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'run'
            args = comparison.arguments('/r', '/m', output)
            with patch.object(comparison, 'load_runtime', side_effect=RuntimeError('CUDA out of memory')) as runtime:
                with self.assertRaisesRegex(RuntimeError, 'out of memory'):
                    comparison.execute(args)
            self.assertEqual(runtime.call_count, 1)
            report = json.loads((output/'failure.json').read_text())
            self.assertFalse(report['automatic_fallback'])
            self.assertEqual(report['args']['batch_size'], 12)
            self.assertEqual(report['args']['micro_batch_size'], 2)
            self.assertEqual(report['args']['grad_accum_steps'], 6)
            self.assertFalse((output/'completed.json').exists())
            self.assertFalse((output/'verified_training.json').exists())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional torch gradient equivalence test')
    def test_accumulation_matches_full_batch_loss_gradients_and_three_updates(self):
        import copy
        import torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            args = comparison.arguments('/r', '/m', '/o', gate=True)
            model = torch.nn.Conv1d(1, 2, 3, padding=1, bias=False)
            with torch.no_grad():
                model.weight.copy_(torch.tensor([[[.2, .7, .1]], [[.6, .1, .3]]]))
            full_model = copy.deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            full_optimizer = torch.optim.AdamW(full_model.parameters(), lr=1e-4, weight_decay=1e-4)
            calls, seen_shapes = [], []
            model.register_forward_pre_hook(lambda module, inputs: seen_shapes.append(tuple(inputs[0].shape)))
            items = list(range(7))

            def load(item, sample_rate, seconds, index, device):
                self.assertEqual(item, items[index % len(items)])
                calls.append(index)
                t = torch.arange(32, dtype=torch.float32)
                clean = torch.sin(t*.17+index*.03)
                music = .4*torch.cos(t*.53+index*.07)
                return clean+music, clean

            def loss_fn(estimate, target):
                estimate = estimate-estimate.mean(dim=-1, keepdim=True)
                target = target-target.mean(dim=-1, keepdim=True)
                projection = ((estimate*target).sum(dim=-1, keepdim=True)*target
                              / target.square().sum(dim=-1, keepdim=True).clamp_min(1e-8))
                ratio = (projection.square().sum(dim=-1)
                         / (estimate-projection).square().sum(dim=-1).clamp_min(1e-8))
                return -(10*torch.log10(ratio.clamp_min(1e-8))).mean()

            legacy = SimpleNamespace(load_train_pair=load, si_snr_loss=loss_fn)
            observation = dict(actual_backward_calls=0, actual_samples_consumed=0)
            for step in range(3):
                optimizer.zero_grad(set_to_none=True)
                full_optimizer.zero_grad(set_to_none=True)
                indices = list(range(step*12, (step+1)*12))
                pairs = [load(items[i % 7], 16000, 3., i, 'cpu') for i in indices]
                mixed, clean = [torch.stack([pair[k] for pair in pairs]) for k in (0, 1)]
                full_loss, speech, music = comparison.fixed_order_loss(full_model(mixed[:, None]),
                                                                       mixed, clean, loss_fn)
                full_loss.backward()
                calls.clear()
                metrics = comparison.accumulate_gradients(model, args, step, items, torch,
                    legacy, 'cpu', observation, capture_input=True)
                self.assertEqual(calls, indices)
                self.assertEqual(metrics['sample_indices'], indices)
                self.assertEqual((metrics['samples_consumed'], metrics['microbatch_calls']), (12, 6))
                for key, expected in (('loss', full_loss), ('speech_si_snr_loss', speech),
                                      ('music_si_snr_loss', music)):
                    self.assertAlmostEqual(metrics[key], expected.item(), places=5)
                expected_hash = hashlib.sha256(mixed.numpy().tobytes()+clean.numpy().tobytes()).hexdigest()
                self.assertEqual(metrics['input_sha256'], expected_hash)
                for parameter, full_parameter in zip(model.parameters(), full_model.parameters()):
                    torch.testing.assert_close(parameter.grad, full_parameter.grad, rtol=2e-5, atol=2e-5)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(full_model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                full_optimizer.step()
            self.assertEqual(observation, dict(actual_backward_calls=18, actual_samples_consumed=36))
            self.assertEqual(seen_shapes, [(2, 1, 32)]*18)
            self.assertEqual({int(state['step']) for state in optimizer.state.values()}, {3})
            for parameter, full_parameter in zip(model.parameters(), full_model.parameters()):
                torch.testing.assert_close(parameter, full_parameter, rtol=2e-5, atol=2e-6)
        finally:
            torch.set_num_threads(threads)


if __name__ == '__main__':
    unittest.main()
