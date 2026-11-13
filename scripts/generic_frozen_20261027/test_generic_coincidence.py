import unittest

import torch

from generic_aligned_units import AlignedContextLite
from generic_coincidence_units import ARCHITECTURES, PARAMETERS, CoincidenceContextLite, coincidence_score


class CoincidenceTests(unittest.TestCase):
    def test_coincidence_prefers_joint_orders_not_a_single_peak(self):
        mass = torch.ones(1, 6, 1, 1)
        balanced = torch.ones(2, 6, 1, 3)
        peaked = balanced * .001
        peaked[:, 0] = 6
        self.assertTrue(torch.all(coincidence_score(balanced, mass) > .9999))
        self.assertTrue(torch.all(coincidence_score(peaked, mass) < .5))

    def test_unsupported_orders_are_excluded_and_bypass(self):
        mass = torch.zeros(1, 6, 2, 1)
        mass[:, :2, 0] = 1
        mass[:, 0, 1] = 1
        value = torch.ones(3, 6, 2, 4)
        baseline = coincidence_score(value, mass)
        value[:, 2:] = 10000
        self.assertTrue(torch.equal(baseline, coincidence_score(value, mass)))
        self.assertTrue(torch.all(baseline > .9999))
        self.assertTrue(torch.equal(coincidence_score(value, mass * 0), torch.ones_like(baseline)))

    def test_scale_stability_finite_gradients_and_silence(self):
        mass = torch.ones(1, 6, 2, 1)
        torch.manual_seed(3407)
        value = (torch.rand(2, 6, 2, 4) + .1).requires_grad_()
        score = coincidence_score(value, mass)
        self.assertTrue(torch.allclose(score, coincidence_score(value * 100, mass), atol=1e-5, rtol=1e-5))
        score.sum().backward()
        self.assertTrue(torch.isfinite(value.grad).all())
        for context in ARCHITECTURES.values():
            model = CoincidenceContextLite(context=context)
            for mag in (torch.zeros(1, 513, 4), torch.ones(1, 513, 4) * 1e8):
                self.assertTrue(all(torch.isfinite(x).all() for x in model.harmonic_features(mag)))

    def test_all_parameters_and_initial_states_identical(self):
        states = []
        for context in ARCHITECTURES.values():
            torch.manual_seed(3407)
            model = CoincidenceContextLite(context=context)
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS)
            self.assertFalse(any("relation" in name for name, _ in model.named_parameters()))
            states.append(model.state_dict())
        for state in states[1:]:
            self.assertEqual(state.keys(), states[0].keys())
            self.assertTrue(all(torch.equal(value, states[0][key]) for key, value in state.items()))

    def test_arithmetic_exact_old_features_and_output(self):
        torch.manual_seed(3407)
        old = AlignedContextLite(context="harmonic", injection="mid")
        model = CoincidenceContextLite(context="arithmetic")
        model.load_state_dict(old.state_dict(), strict=True)
        mag = torch.rand(2, 513, 11) * 10
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(old.harmonic_features(mag), model.harmonic_features(mag))))
        spec = torch.randn(1, 513, 8, 2)
        self.assertTrue(torch.equal(old(spec).separated_spec, model(spec).separated_spec))

    def test_shuffle_preserves_mass_and_coverage_not_topology(self):
        harmonic = CoincidenceContextLite(context="harmonic")
        shuffled = CoincidenceContextLite(context="shuffled")
        self.assertTrue(torch.equal(harmonic.pitch_mask.sum(0), shuffled.pitch_mask.sum(0)))
        self.assertTrue(torch.allclose(harmonic.order_mask.sum(-1), shuffled.order_mask.sum(-1)))
        self.assertFalse(torch.equal(harmonic.order_mask, shuffled.order_mask))
        for model in (harmonic, shuffled, CoincidenceContextLite(context="ordinary")):
            self.assertTrue(torch.allclose(model.order_mask.sum(0), model.pitch_mask))

    def test_gate_changes_features_and_context_receives_gradient(self):
        torch.manual_seed(3407)
        model = CoincidenceContextLite(context="harmonic")
        arithmetic = CoincidenceContextLite(context="arithmetic")
        mag = torch.rand(2, 513, 10) * 10
        self.assertFalse(torch.equal(model.harmonic_features(mag)[0], arithmetic.harmonic_features(mag)[0]))
        # Both output heads and FiLM start at zero; activate a trained-like fixture.
        with torch.no_grad():
            model.mag_head.weight.normal_(0, .02)
            model.phase_head.weight.normal_(0, .02)
            model.harmonic_gain.weight.normal_(0, .02)
            model.harmonic_bias.weight.normal_(0, .02)
        output = model(torch.randn(1, 513, 10, 2)).separated_spec
        output.square().mean().backward()
        self.assertGreater(float(model.pitch_proj[0].weight.grad.abs().max()), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
