"""CPU equivalence and strict CUDA regressions; no training or remote access."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest import mock

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from music_asr_repro.models import losses


@contextmanager
def deterministic(enabled):
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(enabled, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def reference_stft(wave, n_fft, window):
    return torch.stft(wave, n_fft=n_fft, hop_length=max(1, n_fft // 4),
                      win_length=n_fft, window=window, return_complex=True)


def reference_loss(estimate, target, fft_sizes=(512, 1024, 2048)):
    total = estimate.new_zeros(())
    for n_fft in fft_sizes:
        window = torch.hann_window(n_fft, dtype=estimate.dtype, device=estimate.device)
        est = reference_stft(estimate, n_fft, window).abs().clamp_min(1e-7)
        tgt = reference_stft(target, n_fft, window).abs().clamp_min(1e-7)
        total = total + (est - tgt).abs().mean() + (est.log() - tgt.log()).abs().mean()
    return total / len(fft_sizes)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DeterministicSTFTCPU(unittest.TestCase):
    def wave(self, shape, dtype=None):
        return torch.randn(shape, generator=torch.Generator().manual_seed(3407),
                           dtype=dtype or torch.float64)

    def test_explicit_reflection_matches_pad_exactly(self):
        for padding in (0, 1, 15, 16, 256, 1024):
            for shape in ((padding + 7,), (2, padding + 7)):
                with self.subTest(padding=padding, shape=shape):
                    wave = self.wave(shape)
                    reference = torch.nn.functional.pad(
                        wave.reshape(-1, 1, wave.size(-1)), (padding, padding),
                        mode="reflect").reshape(*wave.shape[:-1], wave.size(-1) + 2 * padding)
                    actual = losses._reflect_pad_for_stft(wave, padding)
                    self.assertTrue(torch.equal(actual, reference))

    def test_explicit_stft_forward_exact_and_gradient_close(self):
        for n_fft in (16, 31, 512, 1024, 2048):
            for batched in (False, True):
                with self.subTest(n_fft=n_fft, batched=batched):
                    shape = (2, 4096) if batched else (4096,)
                    original = self.wave(shape).requires_grad_()
                    explicit = original.detach().clone().requires_grad_()
                    window = torch.hann_window(n_fft, dtype=original.dtype)
                    expected = reference_stft(original, n_fft, window)
                    actual = torch.stft(
                        losses._reflect_pad_for_stft(explicit, n_fft // 2),
                        n_fft=n_fft, hop_length=max(1, n_fft // 4),
                        win_length=n_fft, window=window, center=False, return_complex=True)
                    self.assertTrue(torch.equal(actual, expected))
                    expected.abs().square().mean().backward()
                    actual.abs().square().mean().backward()
                    torch.testing.assert_close(explicit.grad, original.grad,
                                               rtol=1e-10, atol=1e-12)

    def test_cpu_uses_original_stft_in_both_modes(self):
        wave = self.wave((2, 128))
        window = torch.hann_window(32, dtype=wave.dtype)
        for enabled in (False, True):
            with self.subTest(strict=enabled), deterministic(enabled):
                expected = reference_stft(wave, 32, window)
                with mock.patch.object(losses, "_reflect_pad_for_stft",
                                       side_effect=AssertionError("CPU padding changed")):
                    with mock.patch.object(torch, "stft", wraps=torch.stft) as stft:
                        actual = losses._spectral_stft(wave, 32, 8, window)
                self.assertTrue(torch.equal(actual, expected))
                self.assertNotIn("center", stft.call_args.kwargs)

    def test_cpu_loss_and_gradient_unchanged(self):
        original = self.wave((2, 4096)).requires_grad_()
        actual_wave = original.detach().clone().requires_grad_()
        target = original.detach().roll(37, -1) * 0.8
        expected = reference_loss(original, target)
        actual = losses.multi_resolution_stft_loss(actual_wave, target)
        self.assertTrue(torch.equal(actual, expected))
        expected.backward()
        actual.backward()
        self.assertTrue(torch.equal(actual_wave.grad, original.grad))

    def test_short_reflection_still_rejected(self):
        for length in (0, 1, 8, 16):
            with self.subTest(length=length):
                wave = self.wave((2, length))
                window = torch.hann_window(32, dtype=wave.dtype)
                with self.assertRaises(RuntimeError):
                    losses._reflect_pad_for_stft(wave, 16)
                with self.assertRaises(RuntimeError):
                    reference_stft(wave, 32, window)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is unavailable")
class DeterministicSTFTCUDA(unittest.TestCase):
    def wave(self):
        return torch.randn((2, 4096), generator=torch.Generator().manual_seed(3407))

    def test_strict_stft_independent_passes_exact_output_and_gradient(self):
        with deterministic(True):
            for n_fft in (31, 512, 1024, 2048):
                results = []
                for _ in range(2):
                    wave = self.wave().cuda().requires_grad_()
                    window = torch.hann_window(n_fft, device="cuda", dtype=wave.dtype)
                    result = losses._spectral_stft(wave, n_fft, max(1, n_fft // 4), window)
                    result.abs().square().mean().backward()
                    results.append((result.detach().cpu(), wave.grad.cpu()))
                with self.subTest(n_fft=n_fft):
                    self.assertTrue(torch.equal(results[0][0], results[1][0]))
                    self.assertTrue(torch.equal(results[0][1], results[1][1]))
                    self.assertTrue(torch.isfinite(results[0][1]).all())

    def test_strict_mrstft_independent_passes_exact_output_and_gradient(self):
        results = []
        with deterministic(True):
            for _ in range(2):
                wave = self.wave().cuda().requires_grad_()
                target = self.wave().roll(37, -1).cuda() * 0.8
                result = 0.04 * losses.multi_resolution_stft_loss(wave, target)
                result.backward()
                results.append((result.detach().cpu(), wave.grad.cpu()))
        self.assertTrue(torch.equal(results[0][0], results[1][0]))
        self.assertTrue(torch.equal(results[0][1], results[1][1]))
        self.assertTrue(torch.isfinite(results[0][1]).all())
        self.assertGreater(results[0][1].abs().sum().item(), 0)

    def test_strict_cuda_matches_cpu_reference_forward_and_gradient(self):
        cpu = self.wave().double().requires_grad_()
        target = cpu.detach().roll(37, -1) * 0.8
        expected = reference_loss(cpu, target)
        expected.backward()
        with deterministic(True):
            gpu = cpu.detach().cuda().requires_grad_()
            actual = losses.multi_resolution_stft_loss(gpu, target.cuda())
            actual.backward()
        torch.testing.assert_close(actual.detach().cpu(), expected.detach(),
                                   rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(gpu.grad.cpu(), cpu.grad, rtol=1e-8, atol=1e-10)

    def test_nonstrict_cuda_keeps_original_stft(self):
        with deterministic(False):
            wave = self.wave().cuda()
            window = torch.hann_window(512, device="cuda")
            expected = reference_stft(wave, 512, window)
            with mock.patch.object(losses, "_reflect_pad_for_stft",
                                   side_effect=AssertionError("non-strict padding changed")):
                with mock.patch.object(torch, "stft", wraps=torch.stft) as stft:
                    actual = losses._spectral_stft(wave, 512, 128, window)
            self.assertTrue(torch.equal(actual, expected))
            self.assertNotIn("center", stft.call_args.kwargs)

    def test_strict_cuda_short_waveform_still_rejected(self):
        with deterministic(True):
            wave = torch.ones(2, 16, device="cuda")
            window = torch.hann_window(32, device="cuda")
            with self.assertRaisesRegex(RuntimeError, "reflect padding"):
                losses._spectral_stft(wave, 32, 8, window)


if __name__ == "__main__":
    unittest.main()
