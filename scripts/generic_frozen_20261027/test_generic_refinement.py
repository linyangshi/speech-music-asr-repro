import unittest

import torch

from generic_refinement_units import ARCHITECTURES, build_refined, persistent_energy, relative_power


class RefinedTests(unittest.TestCase):
    def model(self, arch):
        torch.manual_seed(3407)
        return build_refined(arch, 32, 6)

    def test_parameter_and_initial_state_match(self):
        models = [self.model(arch) for arch in ARCHITECTURES]
        reference = models[0].state_dict()
        for model in models:
            self.assertEqual(sum(p.numel() for p in model.parameters()), 118146)
            self.assertEqual(set(model.state_dict()), set(reference))
            self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in reference.items()))
            self.assertEqual(model.injection_block, 3)
        self.assertFalse(torch.equal(models[0].pitch_mask, models[1].pitch_mask))

    def test_zero_film_keeps_initial_outputs_equal(self):
        value = torch.randn(1, 513, 4, 2)
        models = [self.model(arch) for arch in ARCHITECTURES]
        # Nontrivial shared backbone/readouts emulate the loaded parent weights.
        torch.manual_seed(12)
        state = models[0].state_dict()
        for key, parameter in state.items():
            if not key.startswith(("harmonic_gain.", "harmonic_bias.")):
                parameter.copy_(torch.randn_like(parameter) * .02)
        outputs = []
        with torch.no_grad():
            for model in models:
                model.load_state_dict(state)
                outputs.append(model(value).separated_spec)
        self.assertTrue(all(torch.equal(outputs[0], other) for other in outputs[1:]))

    def test_features_silence_short_and_finite(self):
        for arch in ARCHITECTURES:
            model = self.model(arch)
            for frames in (1, 3, 10):
                energy, spatial = model.harmonic_features(torch.zeros(1, 513, frames))
                self.assertTrue(torch.isfinite(energy).all())
                self.assertTrue(torch.isfinite(spatial).all())
                self.assertEqual(energy.shape, (1, 88, frames))
                self.assertEqual(spatial.shape, (1, 1, 513, frames))

    def test_constant_spectrum_and_scale(self):
        power = relative_power(torch.ones(2, 513, 3))
        self.assertTrue(torch.allclose(power, torch.full_like(power, 1 / 1.001), atol=1e-6))
        value = torch.rand(1, 513, 6) + .1
        self.assertTrue(torch.allclose(relative_power(value), relative_power(value * 3), atol=1e-5))

    def test_persistence_retains_stationary_and_bounds_transients(self):
        steady = torch.ones(1, 88, 11)
        self.assertTrue(torch.allclose(persistent_energy(steady), steady))
        transient = torch.zeros_like(steady)
        transient[:, :, 5] = 1
        weighted = persistent_energy(transient)
        self.assertTrue((weighted <= transient + 1e-8).all())
        self.assertTrue((weighted >= transient * .5).all())
        self.assertLess(weighted[0, 0, 5].item(), .6)

    def test_conditioning_parameters_receive_finite_gradients(self):
        for arch in ARCHITECTURES:
            model = self.model(arch)
            torch.nn.init.normal_(model.harmonic_gain.weight, std=.01)
            torch.nn.init.normal_(model.mag_head.weight, std=.01)
            result = model(torch.randn(1, 513, 5, 2)).separated_spec
            result.square().mean().backward()
            grad = model.pitch_proj[0].weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
