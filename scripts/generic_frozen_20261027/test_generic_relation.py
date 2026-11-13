import unittest

import torch

from generic_aligned_units import AlignedContextLite
from generic_relation_units import ARCHITECTURES, PARAMETERS, RelationContextLite, frequency_permutation
from generic_training import factory


class RelationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_equal_parameter_count_and_initial_state(self):
        states = []
        for arch in ARCHITECTURES:
            torch.manual_seed(3407)
            model = factory(arch, 32, 6)
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS)
            states.append(model.state_dict())
        for state in states[1:]:
            self.assertEqual(states[0].keys(), state.keys())
            self.assertTrue(all(torch.equal(states[0][k], state[k]) for k in state))
        self.assertNotIn("order_mask", states[0])

    def test_partitions_recover_union_and_initial_energy(self):
        magnitude = torch.rand(2, 513, 7) * 3
        for context in ARCHITECTURES.values():
            model = RelationContextLite(context=context)
            torch.testing.assert_close(model.order_mask.sum(0), model.pitch_mask)
            mask = model.pitch_mask
            reference = torch.log1p(torch.einsum("pf,bft->bpt", mask, magnitude.square()) /
                                   mask.sum(-1).clamp_min(1)[None, :, None])
            actual, _ = model.harmonic_features(magnitude)
            torch.testing.assert_close(actual, reference, rtol=2e-6, atol=2e-6)

    def test_original_discretization_support_is_recorded_not_hidden(self):
        model = RelationContextLite(context="harmonic")
        count = (model.order_mask.sum(-1) > 0).sum(0)
        self.assertEqual(int((count == 6).sum()), 44)
        self.assertEqual(torch.nonzero(count == 0).flatten().tolist(), [3])

    def test_shuffled_is_fixed_frequency_not_channel_permutation(self):
        model = RelationContextLite(context="harmonic")
        shuffled = RelationContextLite(context="shuffled")
        permutation = frequency_permutation(model.pitch_mask)
        self.assertTrue(torch.equal(shuffled.order_mask, model.order_mask[:, :, permutation]))
        self.assertTrue(torch.equal(shuffled.pitch_mask, model.pitch_mask[:, permutation]))
        self.assertFalse(torch.equal(shuffled.pitch_mask, model.pitch_mask))
        self.assertTrue(torch.equal(shuffled.order_mask.sum(-1), model.order_mask.sum(-1)))
        self.assertTrue(torch.equal(shuffled.pitch_mask.sum(0), model.pitch_mask.sum(0)))
        self.assertTrue(torch.equal(permutation, frequency_permutation(model.pitch_mask)))

    def test_ordinary_partitions_are_contiguous_and_not_harmonic(self):
        model = RelationContextLite(context="ordinary")
        for part in model.order_mask:
            for row in part:
                indices = torch.nonzero(row > 0).flatten()
                if len(indices) > 1:
                    self.assertTrue(torch.all(indices[1:] - indices[:-1] == 1))

    def test_equal_union_power_can_have_different_order_information(self):
        model = RelationContextLite(context="harmonic")
        pitch = 48  # A4; distinct, nonoverlapping harmonic windows at this FFT grid.
        masses = model.order_mask[:, pitch].sum(-1)
        spectra = []
        for order in (0, 1):
            power = torch.zeros(1, 513, 1)
            support = model.order_mask[order, pitch] > 0
            power[:, support] = 1 / masses[order]
            spectra.append(power.sqrt())
        a, b = [model.order_features(x) for x in spectra]
        ea, eb = [model.harmonic_features(x)[0] for x in spectra]
        torch.testing.assert_close(ea[:, pitch], eb[:, pitch])
        self.assertFalse(torch.allclose(a[2][:, :, pitch], b[2][:, :, pitch]))
        collapsed = RelationContextLite(context="collapsed")
        ca, cb = [collapsed.order_features(x)[2][:, :, pitch] for x in spectra]
        torch.testing.assert_close(ca, cb)
        for spectrum in spectra:
            torch.testing.assert_close(collapsed.order_features(spectrum)[0], model.order_features(spectrum)[0])

    def test_silence_empty_high_orders_and_gradients_finite(self):
        for context in ARCHITECTURES.values():
            model = RelationContextLite(context=context)
            for magnitude in (torch.zeros(1, 513, 3), torch.rand(1, 513, 3)):
                outputs = model.harmonic_features(magnitude)
                self.assertTrue(all(torch.isfinite(x).all() for x in outputs))
            # Both learned layers must receive a real task gradient after zero-init opens.
            optimizer = torch.optim.SGD(model.harmonic_relation.parameters(), lr=.05)
            before = {k: p.detach().clone() for k, p in model.harmonic_relation.named_parameters()}
            magnitude = torch.rand(2, 513, 7)
            for _ in range(4):
                optimizer.zero_grad()
                energy, _ = model.harmonic_features(magnitude)
                energy.square().mean().backward()
                optimizer.step()
            for key, parameter in model.harmonic_relation.named_parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float((parameter - before[key]).abs().max()), 0)

    def test_full_forward_identity_and_backprop(self):
        model = RelationContextLite(context="harmonic")
        spec = torch.randn(1, 513, 9, 2, requires_grad=True)
        result = model(spec).separated_spec
        self.assertEqual(spec.shape, result.shape)
        torch.testing.assert_close(result, spec, rtol=1e-5, atol=1e-5)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(spec.grad).all())

    def test_existing_unwhitened_baseline_is_unchanged(self):
        mag = torch.rand(1, 513, 7)
        base = AlignedContextLite(injection="mid")
        model = RelationContextLite()
        for a, b in zip(base.harmonic_features(mag), model.harmonic_features(mag)):
            torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
