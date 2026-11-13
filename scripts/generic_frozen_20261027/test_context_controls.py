"""Local CPU regressions; run with the legacy project's dependencies/PYTHONPATH.

    python -m unittest discover -s output/experiments_20261023/source \
        -p test_context_controls.py -v

No training, audio loading, dependency mocks, or remote access is required.
"""

from __future__ import annotations

import unittest

import torch

from generic_context_controls import (
    OrdinaryContextPhaseLite,
    build_control,
    ordinary_frequency_mask,
)
from generic_units_legacy import (
    HarmonicPhaseLite,
    UnitOutput,
    build_unit,
    context_frequency_mask,
)


class ContextControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def make_pair(self, channels=32, blocks=6, sample_rate=16000, n_fft=1024):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3407)
            harmonic = HarmonicPhaseLite(
                channels, blocks, sample_rate=sample_rate, n_fft=n_fft
            )
            harmonic_rng = torch.get_rng_state().clone()
            torch.manual_seed(3407)
            ordinary = build_control(
                "phase_ordinary_context_lite", channels, blocks, sample_rate, n_fft
            )
            self.assertTrue(torch.equal(harmonic_rng, torch.get_rng_state()))
        self.assertIsInstance(ordinary, OrdinaryContextPhaseLite)
        return harmonic, ordinary

    @staticmethod
    def spectrum(n_fft=1024):
        generator = torch.Generator().manual_seed(1204)
        return torch.randn(2, n_fft // 2 + 1, 5, 2, generator=generator)

    @staticmethod
    def activate_heads(model):
        with torch.no_grad():
            for head in (model.mag_head, model.phase_head):
                head.weight.copy_(
                    torch.linspace(-0.05, 0.08, head.weight.numel()).reshape_as(
                        head.weight
                    )
                )

    @staticmethod
    def activate_film(model):
        with torch.no_grad():
            for layer in (model.harmonic_gain, model.harmonic_bias):
                layer.weight.copy_(
                    torch.linspace(-0.08, 0.06, layer.weight.numel()).reshape_as(
                        layer.weight
                    )
                )

    def test_exact_parameter_count_and_same_seed_trainable_state(self):
        for channels, blocks, sample_rate, n_fft in (
            (32, 6, 16000, 1024),
            (8, 2, 8000, 256),
            (16, 1, 22050, 511),
        ):
            with self.subTest(channels=channels, blocks=blocks, n_fft=n_fft):
                harmonic, ordinary = self.make_pair(
                    channels, blocks, sample_rate, n_fft
                )
                expected = dict(harmonic.named_parameters())
                actual = dict(ordinary.named_parameters())
                self.assertEqual(expected.keys(), actual.keys())
                self.assertEqual(
                    sum(p.numel() for p in expected.values()),
                    sum(p.numel() for p in actual.values()),
                )
                if channels == 32 and blocks == 6:
                    self.assertEqual(
                        sum(p.numel() for p in actual.values() if p.requires_grad),
                        118146,
                    )
                for name in expected:
                    self.assertEqual(
                        expected[name].requires_grad, actual[name].requires_grad
                    )
                    torch.testing.assert_close(
                        expected[name], actual[name], rtol=0, atol=0
                    )
                self.assertEqual(
                    harmonic.state_dict().keys(), ordinary.state_dict().keys()
                )
                self.assertEqual(ordinary.pitch_proj[0].in_channels, 88)
                self.assertFalse(ordinary.use_preserve)
                self.assertFalse(ordinary.use_residual)
                self.assertIs(
                    OrdinaryContextPhaseLite.forward, HarmonicPhaseLite.forward
                )
                self.assertIs(
                    OrdinaryContextPhaseLite.harmonic_features,
                    HarmonicPhaseLite.harmonic_features,
                )

    def test_mask_is_fixed_contiguous_soft_and_not_a_channel_shuffle(self):
        before = torch.get_rng_state().clone()
        mask = ordinary_frequency_mask()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.testing.assert_close(mask, ordinary_frequency_mask(), rtol=0, atol=0)
        self.assertEqual(mask.shape, (88, 513))
        self.assertFalse(mask.requires_grad)
        self.assertTrue(torch.isfinite(mask).all())
        self.assertTrue(((mask > 0) & (mask < 1)).any())
        self.assertTrue((mask.sum(dim=0) > 0).all())
        self.assertTrue((mask.sum(dim=1) > 0).all())
        self.assertTrue(((mask > 0).sum(dim=0) > 1).any())
        torch.testing.assert_close(
            mask.sum(dim=0), torch.ones(513), rtol=1e-5, atol=1e-5
        )
        for row in mask:
            support = torch.nonzero(row > 0).flatten()
            self.assertEqual(support.numel(), int(support[-1] - support[0] + 1))
        for mode in ("harmonic", "linear_band", "shuffled_harmonic"):
            legacy = context_frequency_mask(mode, sample_rate=16000, n_fft=1024)
            self.assertFalse(torch.equal(mask, legacy))
            # Every old row is binary; no permutation of those rows yields this mask.
            self.assertTrue(((legacy == 0) | (legacy == 1)).all())

    def test_exact_uniform_triangular_weights_and_coarse_minimum_width(self):
        expected = torch.tensor(
            [
                [1.0, 0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 1.0, 0.5, 0.0],
                [0.0, 0.0, 0.0, 0.5, 1.0],
            ]
        )
        torch.testing.assert_close(
            ordinary_frequency_mask(n_fft=8, num_bands=3), expected, rtol=0, atol=0
        )
        expected_coarse = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.0, 0.0, 1.0],
            ]
        )
        torch.testing.assert_close(
            ordinary_frequency_mask(n_fft=4, num_bands=5),
            expected_coarse,
            rtol=0,
            atol=0,
        )

    def test_coarse_fft_masks_have_no_dead_context_channels(self):
        for n_fft in (2, 31, 64, 174, 1024):
            with self.subTest(n_fft=n_fft):
                mask = ordinary_frequency_mask(n_fft)
                self.assertTrue((mask.sum(dim=0) > 0).all())
                self.assertTrue((mask.sum(dim=1) > 0).all())
        for n_fft, num_bands in ((0, 88), (1, 88), (1024, 1)):
            with self.subTest(n_fft=n_fft, num_bands=num_bands):
                with self.assertRaises(ValueError):
                    ordinary_frequency_mask(n_fft, num_bands)

    def test_initial_forward_is_identical_and_identity(self):
        harmonic, ordinary = self.make_pair()
        spec = self.spectrum()
        with torch.no_grad():
            expected = harmonic(spec)
            actual = ordinary(spec)
        self.assertIsInstance(actual, UnitOutput)
        self.assertEqual(actual.separated_spec.shape, spec.shape)
        torch.testing.assert_close(
            actual.separated_spec, expected.separated_spec, rtol=0, atol=0
        )
        torch.testing.assert_close(actual.separated_spec, spec, rtol=1e-5, atol=1e-6)
        for layer in (
            ordinary.harmonic_gain,
            ordinary.harmonic_bias,
            ordinary.mag_head,
            ordinary.phase_head,
        ):
            self.assertEqual(torch.count_nonzero(layer.weight).item(), 0)
            self.assertEqual(torch.count_nonzero(layer.bias).item(), 0)

    def test_zero_film_keeps_backbone_equal_even_with_active_output_heads(self):
        harmonic, ordinary = self.make_pair()
        for model in (harmonic, ordinary):
            self.activate_heads(model)
        spec = self.spectrum()
        with torch.no_grad():
            expected = harmonic(spec).separated_spec
            actual = ordinary(spec).separated_spec
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(torch.allclose(actual, spec))

    def test_nonzero_film_changes_context_hidden_and_output(self):
        harmonic, ordinary = self.make_pair()
        spec = self.spectrum()
        mag = spec.square().sum(dim=-1).sqrt()
        with torch.no_grad():
            harmonic_energy, harmonic_map = harmonic.harmonic_features(mag)
            ordinary_energy, ordinary_map = ordinary.harmonic_features(mag)
        self.assertFalse(torch.allclose(harmonic_energy, ordinary_energy))
        self.assertFalse(torch.allclose(harmonic_map, ordinary_map))
        hidden = {}

        def capture(name):
            def hook(module, args):
                hidden[name] = args[0].detach().clone()

            return hook

        handles = []
        for name, model in (("harmonic", harmonic), ("ordinary", ordinary)):
            self.activate_film(model)
            handles.append(model.mag_head.register_forward_pre_hook(capture(name)))
        try:
            with torch.no_grad():
                expected = harmonic(spec).separated_spec
                actual = ordinary(spec).separated_spec
            self.assertFalse(torch.allclose(hidden["harmonic"], hidden["ordinary"]))
            # FiLM alone cannot change the output while BOTH output heads are zero.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for model in (harmonic, ordinary):
                self.activate_heads(model)
            with torch.no_grad():
                expected = harmonic(spec).separated_spec
                actual = ordinary(spec).separated_spec
            self.assertFalse(torch.allclose(actual, expected, rtol=1e-5, atol=1e-6))
            self.assertTrue(torch.isfinite(actual).all())
        finally:
            for handle in handles:
                handle.remove()

    def test_output_loss_reaches_projection_and_every_trainable_tensor(self):
        _, ordinary = self.make_pair()
        self.activate_heads(ordinary)
        self.activate_film(ordinary)
        spec = self.spectrum()
        output = ordinary(spec).separated_spec
        (output - 0.3 * spec).square().mean().backward()
        for name, parameter in ordinary.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)
        projection_gradient = ordinary.pitch_proj[0].weight.grad
        # Every one of the 88 projection input columns participates in the loss.
        self.assertTrue((projection_gradient.abs().sum(dim=(0, 2)) > 0).all())

    def test_buffer_and_checkpoint_round_trip_keep_ordinary_operator(self):
        _, ordinary = self.make_pair(channels=8, blocks=1, n_fft=64)
        self.assertNotIn("pitch_mask", ordinary.state_dict())
        self.assertIn("pitch_mask", dict(ordinary.named_buffers()))
        restored = build_control("phase_ordinary_context_lite", 8, 1, 16000, 64)
        self.activate_heads(ordinary)
        self.activate_film(ordinary)
        restored.load_state_dict(ordinary.state_dict(), strict=True)
        ordinary.double()
        restored.double()
        self.assertEqual(ordinary.pitch_mask.dtype, torch.float64)
        spec = self.spectrum(n_fft=64).double()
        with torch.no_grad():
            torch.testing.assert_close(
                ordinary(spec).separated_spec,
                restored(spec).separated_spec,
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            ordinary.pitch_mask, ordinary_frequency_mask(64).double(), rtol=0, atol=0
        )

    def test_factory_defers_legacy_and_unknown_architectures_without_rng_use(self):
        for arch in (
            "phase_linear_context_lite",
            "phase_shuffled_context_lite",
            "phase_harmonic_lite",
            "unknown",
        ):
            with self.subTest(arch=arch):
                before = torch.get_rng_state().clone()
                self.assertIsNone(build_control(arch, 32, 6))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for arch, mode in (
            ("phase_linear_context_lite", "linear_band"),
            ("phase_shuffled_context_lite", "shuffled_harmonic"),
        ):
            model = build_unit(arch, 8, 1, sample_rate=8000, n_fft=256)
            self.assertIs(type(model), HarmonicPhaseLite)
            self.assertEqual(model.context_mode, mode)
            torch.testing.assert_close(
                model.pitch_mask,
                context_frequency_mask(mode, sample_rate=8000, n_fft=256),
            )


if __name__ == "__main__":
    unittest.main()
