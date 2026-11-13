import unittest
from pathlib import Path

import torch

from generic_aligned_units import ARCHITECTURES, AlignedContextLite
from generic_context_controls import ordinary_frequency_mask
from generic_training import factory
from generic_units_legacy import PhaseLite, context_frequency_mask


class AlignedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(3407)

    def test_parameter_count_keys_and_identical_initialization(self):
        reference = None
        for arch in ARCHITECTURES:
            torch.manual_seed(3407)
            model = factory(arch, 32, 6)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 118146)
            state = model.state_dict()
            if reference is not None:
                self.assertEqual(state.keys(), reference.keys())
                for key in state:
                    torch.testing.assert_close(state[key], reference[key], rtol=0, atol=0)
            reference = state

    def test_original_masks_preserved(self):
        for context, expected in [("harmonic", context_frequency_mask("harmonic", sample_rate=16000, n_fft=1024)),
                                  ("ordinary", ordinary_frequency_mask(1024))]:
            model = AlignedContextLite(context=context)
            torch.testing.assert_close(model.pitch_mask, expected, rtol=0, atol=0)

    def test_projection_matches_explicit_formula(self):
        model = AlignedContextLite(8, 2, n_fft=64)
        energy = torch.rand(2, 88, 5)
        expected = torch.zeros(2, 8, 33, 5)
        for pitch in range(88):
            expected += (model.pitch_proj[0].weight[:, pitch, 0][None, :, None, None]
                         * energy[:, pitch, :][:, None, None, :]
                         * model.pitch_mask[pitch, :][None, None, :, None])
        expected /= model.pitch_mask.sum(0).clamp_min(1)[None, None, :, None]
        expected += model.pitch_proj[0].bias[None, :, None, None]
        torch.testing.assert_close(model.aligned_projection(energy), expected, rtol=1e-5, atol=1e-6)

    def test_one_pitch_support_is_frequency_aligned_before_normalization(self):
        model = AlignedContextLite(8, 2)
        model.pitch_proj[0].bias.data.zero_()
        pitch = int(model.pitch_mask.sum(1).argmax())
        energy = torch.zeros(1, 88, 3)
        energy[:, pitch] = 1
        projected = model.aligned_projection(energy)
        outside = model.pitch_mask[pitch] == 0
        self.assertEqual(float(projected[:, :, outside].abs().sum()), 0)
        self.assertGreater(float(projected.abs().sum()), 0)

    def test_parent_output_preserved_at_zero_film(self):
        parent = PhaseLite(8, 6)
        with torch.no_grad():
            parent.mag_head.weight.normal_(0, .02)
            parent.phase_head.weight.normal_(0, .02)
        spec = torch.randn(2, 33, 7, 2)
        for arch in ARCHITECTURES:
            model = factory(arch, 8, 6, n_fft=64)
            missing, unexpected = model.load_state_dict(parent.state_dict(), strict=False)
            self.assertFalse(unexpected)
            self.assertTrue(all(k.startswith(("pitch_proj.", "harmonic_gain.", "harmonic_bias.")) for k in missing))
            torch.testing.assert_close(model(spec).separated_spec, parent(spec).separated_spec, rtol=0, atol=0)

    @unittest.skipUnless(Path("/home/linyangshi/speech_music_asr_repro/runs/generic_revision_20261023/generic_stage1_s3407/model.pt").exists(), "Actual remote parent required")
    def test_actual_trained_parent_output_preserved(self):
        path = "/home/linyangshi/speech_music_asr_repro/runs/generic_revision_20261023/generic_stage1_s3407/model.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        parent = PhaseLite(32, 6)
        parent.load_state_dict(checkpoint["model"], strict=True)
        spec = torch.randn(1, 513, 5, 2)
        with torch.no_grad():
            reference = parent(spec).separated_spec
            for arch in ARCHITECTURES:
                model = factory(arch, 32, 6)
                model.load_state_dict(checkpoint["model"], strict=False)
                torch.testing.assert_close(model(spec).separated_spec, reference, rtol=0, atol=0)

    def test_injection_order(self):
        for injection, before in [("mid", 3), ("late", 6)]:
            model = AlignedContextLite(8, 6, n_fft=64, injection=injection)
            events = []
            hooks = [block.register_forward_hook(lambda m, a, o, i=i: events.append(i))
                     for i, block in enumerate(model.blocks, start=1)]
            hooks += [model.harmonic_gain.register_forward_hook(lambda m, a, o: events.append("gain"))]
            model(torch.randn(1, 33, 7, 2))
            self.assertEqual(events.index("gain"), before)
            for hook in hooks:
                hook.remove()

    def test_branch_learns_after_zero_film_first_update(self):
        for arch in ARCHITECTURES:
            model = factory(arch, 8, 6, n_fft=64)
            with torch.no_grad():
                model.mag_head.weight.normal_(0, .02)
                model.phase_head.weight.normal_(0, .02)
            initial = model.pitch_proj[0].weight.detach().clone()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0)
            for step in range(2):
                opt.zero_grad()
                output = model(torch.randn(2, 33, 7, 2)).separated_spec
                output.square().mean().backward()
                grad = model.pitch_proj[0].weight.grad
                self.assertTrue(bool(torch.isfinite(grad).all()))
                if step == 1:
                    self.assertGreater(float(grad.abs().sum()), 0)
                opt.step()
            self.assertGreater(float((model.pitch_proj[0].weight - initial).abs().max()), 0)

    def test_silence_and_state_roundtrip(self):
        for arch in ARCHITECTURES:
            model = factory(arch, 8, 2, n_fft=64)
            other = factory(arch, 8, 2, n_fft=64)
            other.load_state_dict(model.state_dict(), strict=True)
            silent = torch.zeros(1, 33, 4, 2)
            self.assertTrue(bool(torch.isfinite(model(silent).separated_spec).all()))
            torch.testing.assert_close(model(silent).separated_spec, other(silent).separated_spec, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
