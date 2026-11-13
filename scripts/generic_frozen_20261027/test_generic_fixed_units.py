import unittest
import torch
from generic_aligned_units import AlignedContextLite
from generic_fixed_units import FixedShuffledContextLite, PARAMETERS
from generic_fixed_training import factory


class FixedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3407)

    def test_same_weights_parameters_rng_and_pooling(self):
        reference = AlignedContextLite(injection="mid")
        rng = torch.get_rng_state()
        torch.manual_seed(3407)
        control = FixedShuffledContextLite()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in control.parameters()), PARAMETERS)
        self.assertEqual(reference.state_dict().keys(), control.state_dict().keys())
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, control.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(control.injection_block, 3)
        self.assertIs(control.harmonic_features.__func__, reference.harmonic_features.__func__)
        self.assertIs(control.aligned_projection.__func__, reference.aligned_projection.__func__)

    def test_topology_not_labels_preserves_support(self):
        a = AlignedContextLite(injection="mid").pitch_mask
        b = FixedShuffledContextLite().pitch_mask
        self.assertFalse(torch.equal(a, b))
        torch.testing.assert_close(a.sum(0), b.sum(0), rtol=0, atol=0)
        torch.testing.assert_close(a.sum(1), b.sum(1), rtol=0, atol=0)
        old_rows = {tuple(row.tolist()) for row in a}
        self.assertTrue(any(tuple(row.tolist()) not in old_rows for row in b))
        torch.testing.assert_close(b, FixedShuffledContextLite().pitch_mask, rtol=0, atol=0)

    def test_arithmetic_extraction_uses_permuted_template(self):
        model = FixedShuffledContextLite(8, 6)
        mag = torch.rand(2, 513, 5)
        expected = torch.log1p(torch.einsum("pf,bft->bpt", model.pitch_mask, mag.square()) /
                               model.pitch_mask.sum(1).clamp_min(1)[None, :, None])
        torch.testing.assert_close(model.harmonic_features(mag)[0], expected)

    def test_forward_gradients_and_roundtrip(self):
        model = factory("phase_fixed_shuffled", 8, 6, n_fft=64)
        with torch.no_grad():
            model.mag_head.weight.normal_(0, .02)
            model.phase_head.weight.normal_(0, .02)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
        initial = model.pitch_proj[0].weight.detach().clone()
        for _ in range(2):
            optimizer.zero_grad()
            value = model(torch.randn(2, 33, 7, 2)).separated_spec
            self.assertTrue(bool(torch.isfinite(value).all()))
            value.square().mean().backward()
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
            optimizer.step()
        self.assertGreater(float((model.pitch_proj[0].weight - initial).abs().max()), 0)
        copy = factory("phase_fixed_shuffled", 8, 6, n_fft=64)
        copy.load_state_dict(model.state_dict(), strict=True)
        silent = torch.zeros(1, 33, 4, 2)
        torch.testing.assert_close(model(silent).separated_spec, copy(silent).separated_spec, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
