"""Small CUDA checks before the fixed-budget independent-estimator runs."""
import json
import os
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from generic_condition_estimator_v3 import FullEstimator, objective


class EstimatorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    def test_variants(self):
        for variant in ("sym", "asym", "corr"):
            with self.subTest(variant=variant):
                torch.manual_seed(3407)
                mask = torch.ones(88, 513)
                mask[3] = 0
                model = FullEstimator(variant, mask).cuda()
                count = sum(p.numel() for p in model.parameters())
                self.assertTrue(1_000_000 <= count <= 2_000_000)
                magnitude = torch.rand(2, 513, 31, device="cuda")
                energy = torch.rand(2, 88, 31, device="cuda")
                energy[:, 3] = 0
                first = energy * .7 if variant == "corr" else None
                pred, confidence = model(magnitude, energy, first)
                repeated = model(magnitude, energy, first)
                for a, b in zip((pred, confidence), repeated):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assertEqual(pred.shape, energy.shape)
                self.assertTrue(bool(((pred >= 0) & (pred <= energy + 1e-6)).all()))
                self.assertTrue(bool((pred[:, 3] == 0).all()))
                loss, _, _ = objective(pred, confidence, energy * .8, variant)
                self.assertTrue(bool(loss.isfinite()))
                before = model.output_head.weight.detach().clone()
                loss.backward()
                self.assertTrue(all(p.grad is None or bool(p.grad.isfinite().all()) for p in model.parameters()))
                torch.optim.AdamW(model.parameters(), lr=3e-4).step()
                self.assertFalse(torch.equal(before, model.output_head.weight))
                zero = torch.zeros_like(energy)
                silent, conf = model(torch.zeros_like(magnitude), zero, zero if variant == "corr" else None)
                torch.testing.assert_close(silent, zero, atol=0, rtol=0)
                self.assertTrue(bool(conf.isfinite().all()))
                restored = FullEstimator(variant).cuda()
                restored.load_state_dict(model.state_dict(), strict=True)
                left, right = model(magnitude, energy, first), restored(magnitude, energy, first)
                for a, b in zip(left, right):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                print(json.dumps(dict(variant=variant, parameters=count, passed=True)), flush=True)

    def test_asymmetric_weight(self):
        clean = torch.tensor([[[.1, .2, .3]]])
        pred = torch.tensor([[[0., .1, .4]]])
        confidence = torch.zeros_like(pred)
        _, sym, _ = objective(pred, confidence, clean, "sym")
        _, asym, _ = objective(pred, confidence, clean, "asym")
        torch.testing.assert_close(asym - sym, torch.tensor(.1 / 3))

    def test_invalid_mask(self):
        with self.assertRaises(ValueError):
            FullEstimator("sym", torch.zeros(88, 513))
        with self.assertRaises(ValueError):
            FullEstimator("sym", -torch.ones(88, 513))


if __name__ == "__main__":
    unittest.main()
