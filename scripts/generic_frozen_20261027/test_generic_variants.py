import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from generic_training import factory
from generic_variant_units import ARCHITECTURES, soft_harmonic_mask
import generic_tuning as tuning


class VariantTests(unittest.TestCase):
    def test_soft_mask_nonnegative_finite_and_all_pitch_rows_present(self):
        for fft in (64, 400, 1024):
            mask = soft_harmonic_mask(n_fft=fft)
            self.assertEqual(mask.shape, (88, fft // 2 + 1))
            self.assertTrue(bool(torch.isfinite(mask).all()))
            self.assertTrue(bool((mask >= 0).all()))
            self.assertTrue(bool((mask.sum(1) > 0).all()))
            torch.testing.assert_close(mask, soft_harmonic_mask(n_fft=fft), rtol=0, atol=0)

    def test_same_parameters_and_initial_weights(self):
        models = []
        for arch in ARCHITECTURES:
            torch.manual_seed(3407)
            model = factory(arch, 32, 6)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 118146)
            models.append(model)
        for other in models[1:]:
            self.assertEqual(models[0].state_dict().keys(), other.state_dict().keys())
            for key, value in models[0].state_dict().items():
                torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)

    def test_identity_initialization_and_finite_silent_features(self):
        for arch in ARCHITECTURES:
            model = factory(arch, 8, 1, n_fft=64)
            spec = torch.randn(2, 33, 7, 2)
            torch.testing.assert_close(model(spec).separated_spec, spec, rtol=1e-5, atol=1e-6)
            energy, frequency_map = model.harmonic_features(torch.zeros(2, 33, 7))
            self.assertTrue(bool(torch.isfinite(energy).all()))
            self.assertTrue(bool(torch.isfinite(frequency_map).all()))

    def test_context_and_gradients_are_active(self):
        for arch in ARCHITECTURES:
            model = factory(arch, 8, 1, n_fft=64)
            with torch.no_grad():
                model.mag_head.weight.fill_(.03)
                model.phase_head.weight.fill_(.01)
                model.harmonic_gain.weight.fill_(.02)
                model.harmonic_bias.weight.fill_(.01)
            spec = torch.randn(2, 33, 7, 2, requires_grad=True)
            result = model(spec).separated_spec
            result.square().mean().backward()
            self.assertTrue(bool(torch.isfinite(result).all()))
            self.assertTrue(bool(torch.isfinite(spec.grad).all()))
            self.assertGreater(float(model.pitch_proj[0].weight.grad.abs().sum()), 0)

    def test_gate_then_only_three_single_seed_jobs(self):
        jobs = tuning.build_jobs()
        self.assertEqual(len(jobs), 4)
        self.assertTrue(all(j["seed"] == 3407 for j in jobs))
        self.assertTrue(all(j["depends"] == ["generic_repeat_gate"] for j in jobs[1:]))
        for job in jobs[1:]:
            commands = tuning.commands(job)
            self.assertEqual([phase for phase, _ in commands], ["train", "dev_words"])
            self.assertIn("3000", commands[0][1])
            self.assertIn(tuning.PARENT, commands[0][1])
            self.assertTrue(all("test" not in argument for _, command in commands for argument in command))

    def test_worker_entry_uses_new_queue_wrapper(self):
        self.assertEqual(tuning.queue.QUEUE, tuning.QUEUE)
        self.assertEqual(tuning.queue.__file__, tuning.__file__)
        self.assertIn("generic_tuning_20261024", str(tuning.QUEUE))

    def test_pending_summary_never_invents_dev_or_test(self):
        with patch.object(Path, "exists", return_value=False), patch.object(tuning.queue, "write_json") as write:
            tuning.publish({"status": "running", "jobs": tuning.build_jobs()})
            result = write.call_args_list[-1].args[1]
            self.assertFalse(result["test_evaluated"])
            self.assertEqual(len(result["results"]), 3)
            self.assertTrue(all(r["dev"] is None for r in result["results"]))


if __name__ == "__main__":
    unittest.main()
