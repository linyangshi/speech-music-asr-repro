import math
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from generic_attribution_units import ARCHITECTURES, build_attributed, music_attribution_loss
from generic_units_legacy import PhaseLite
import generic_training
import generic_train


class AttributionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3407)

    def test_exact_parameter_keys_initial_values_and_count(self):
        states = []
        for arch in ARCHITECTURES:
            torch.manual_seed(3407)
            model = build_attributed(arch, 32, 6)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 118146)
            states.append(model.state_dict())
        for state in states[1:]:
            self.assertEqual(state.keys(), states[0].keys())
            for key in state:
                torch.testing.assert_close(state[key], states[0][key], atol=0, rtol=0)

    def test_exact_parent_output_at_zero_film_and_no_inference_target(self):
        parent = PhaseLite(8, 6)
        with torch.no_grad():
            parent.mag_head.weight.normal_(0, .01)
            parent.phase_head.weight.normal_(0, .01)
        spec = torch.randn(2, 33, 8, 2)
        for arch in ARCHITECTURES:
            model = build_attributed(arch, 8, 6, n_fft=64)
            model.load_state_dict(parent.state_dict(), strict=False)
            output = model(spec)
            torch.testing.assert_close(output.separated_spec, parent(spec).separated_spec, atol=0, rtol=0)
            self.assertEqual(output.music_logits.shape, spec.shape[:-1])
            self.assertIsNone(model._music_logits)
            model.eval()
            torch.testing.assert_close(model(spec).separated_spec, output.separated_spec, atol=0, rtol=0)

    @unittest.skipUnless(Path('/home/linyangshi/speech_music_asr_repro/runs/generic_revision_20261023/generic_stage1_s3407/model.pt').exists(), 'Remote parent required')
    def test_actual_trained_parent_output_preserved(self):
        path = '/home/linyangshi/speech_music_asr_repro/runs/generic_revision_20261023/generic_stage1_s3407/model.pt'
        state = torch.load(path, map_location='cpu', weights_only=False)['model']
        parent = PhaseLite(32, 6)
        parent.load_state_dict(state, strict=True)
        spec = torch.randn(1, 513, 4, 2)
        with torch.no_grad():
            for arch in ARCHITECTURES:
                model = build_attributed(arch, 32, 6)
                model.load_state_dict(state, strict=False)
                torch.testing.assert_close(model(spec).separated_spec, parent(spec).separated_spec, atol=0, rtol=0)

    def test_music_power_target_and_gradient_direction(self):
        speech = torch.ones(1, 3, 4, 2)
        for multiplier, expected_sign in ((1., 1), (2., 0), (3., -1)):
            logits = torch.zeros(1, 3, 4, requires_grad=True)
            loss = music_attribution_loss(logits, multiplier * speech, speech)
            self.assertAlmostEqual(loss.item(), math.log(2), places=6)
            loss.backward()
            if expected_sign:
                self.assertTrue(bool((expected_sign * logits.grad > 0).all()))
            else:
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_destructive_interference_uses_source_not_mixture_power(self):
        speech = torch.ones(1, 3, 4, 2)
        logits = torch.zeros(1, 3, 4, requires_grad=True)
        music_attribution_loss(logits, torch.zeros_like(speech), speech).backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_silence_is_finite_ignored_and_targets_detached(self):
        logits = torch.randn(1, 3, 4, requires_grad=True)
        empty = torch.zeros(1, 3, 4, 2, requires_grad=True)
        loss = music_attribution_loss(logits, empty, empty)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertIsNone(empty.grad)
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            music_attribution_loss(torch.zeros(1, 3), torch.zeros(1, 3, 4, 2), torch.zeros(1, 3, 4, 2))

    def test_fixed_readout_and_gate_formula(self):
        model = build_attributed('phase_attributed_harmonic_mid', 8, 6, n_fft=64)
        energy, fmap = model.harmonic_features(torch.rand(1, 33, 6))
        normal = model.pitch_proj[1](model.aligned_projection(energy))
        confidence = normal[:, :1].sigmoid()
        expected = torch.cat([F.silu(normal) * confidence, fmap * confidence], 1)
        torch.testing.assert_close(model.aligned_context(energy, fmap), expected)

    def test_auxiliary_gradient_reaches_projection_on_first_step(self):
        for context in ('ordinary', 'harmonic'):
            model = build_attributed('phase_attributed_' + context + '_late', 8, 6, n_fft=64)
            mixture = torch.randn(1, 33, 7, 2)
            speech = .3 * mixture
            output = model(mixture)
            loss = music_attribution_loss(output.music_logits, mixture, speech)
            loss.backward()
            grad = model.pitch_proj[0].weight.grad
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(float(grad.abs().sum()), 0)

    def test_roundtrip_has_no_hidden_target_state(self):
        arch = 'phase_attributed_harmonic_late'
        a, b = [build_attributed(arch, 8, 6, n_fft=64) for _ in range(2)]
        spec = torch.randn(1, 33, 4, 2)
        a(spec)
        b.load_state_dict(a.state_dict(), strict=True)
        torch.testing.assert_close(a(spec).music_logits, b(spec).music_logits, atol=0, rtol=0)

    def test_actual_trainer_updates_saves_and_reloads_without_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'fixture.jsonl'
            manifest.write_text('{"id":"fixture"}\n')
            wav = torch.sin(torch.arange(1600) * .07) * .1
            music = torch.cos(torch.arange(1600) * .13) * .03
            args = SimpleNamespace(seed=3407, allow_nondeterministic=False, device='cpu',
                out_dir=str(root/'run'), arch='phase_attributed_harmonic_mid', channels=8, blocks=6,
                sample_rate=16000, n_fft=64, hop_length=16, init_checkpoint='', manifest=str(manifest),
                lr=3e-5, weight_decay=1e-4, steps=2, grad_accum_steps=1, batch_size=1, seconds=.1,
                spectral_weight=1., si_snr_weight=.001, mrstft_weight=0., music_weight=.02,
                max_grad_norm=1., log_every=1, save_every=2)
            with patch.object(generic_train.legacy, 'load_train_pair', return_value=(wav+music,wav)):
                generic_train.train(args)
            history = json.loads((root/'run/loss_history.json').read_text())
            self.assertGreater(history[0]['music_parameter_max_update'],0)
            self.assertTrue(all(math.isfinite(r['music_loss']) for r in history))
            completed = json.loads((root/'run/completed.json').read_text())
            self.assertTrue(completed['parameters_changed'])
            self.assertEqual(completed['steps'],2)
            self.assertTrue((root/'run/checkpoint_step2.pt').exists())
            loaded, _ = generic_train.legacy.load_unit_checkpoint(str(root/'run/model.pt'),torch.device('cpu'))
            self.assertEqual(loaded.context_mode,'attributed_harmonic_mid')


if __name__ == '__main__':
    unittest.main()
