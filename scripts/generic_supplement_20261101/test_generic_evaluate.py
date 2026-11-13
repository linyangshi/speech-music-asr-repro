"""Torch-free argument, identity and metric regression tests."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("generic_evaluation_sidecar", Path(__file__).with_name("generic_evaluate.py"))
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class EvaluationTests(unittest.TestCase):
    def args(self, *extra):
        return evaluation.parse_args(["--root", "/tmp/project", "--out-dir", "/tmp/eval", *extra])

    def invalid(self, *extra):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args(*extra)

    def row(self, identity, ref="A B C", hyp="A B", snr="0", quality=2.):
        return dict(id=identity, manifest_index=0, snr_db=snr, ref=ref, hyp=hyp,
                    speech_sha256="speech", mixture_sha256="mixed", enhanced_sha256="output",
                    si_snr_improvement=quality, **evaluation.alignment(ref, hyp))

    def test_import_without_torch(self):
        import sys
        with patch.dict(sys.modules, {"torch": None, "torchaudio": None}):
            SPEC.loader.exec_module(evaluation)
            self.assertEqual(self.args("--manifest", "/tmp/manifest").backend, "base")

    def test_normalization_matches_frozen(self):
        self.assertEqual(evaluation.normalize_text("Don't, it's 123!"), "DON T IT S")

    def test_ctc_arguments(self):
        args = self.args("--manifest", "/tmp/list", "--backend", "hubert", "--front-end", "mixed")
        self.assertEqual(args.keep_snrs, "-5,0,5,10")
        self.assertEqual(args.frozen, Path("/tmp/project/scripts/generic_frozen_20261027").resolve())
        self.invalid("--manifest", "/tmp/m", "--front-end", "convtasnet")
        self.invalid("--manifest", "/tmp/m", "--checkpoint", "/tmp/model")
        self.invalid("--manifest", "/tmp/m", "--keep-snrs", "nan")
        self.invalid("--manifest", "/tmp/m", "--limit", "3")

    def test_smoke_profile_and_prepare(self):
        smoke = self.args("--manifest", "/tmp/m", "--out-dir", "/tmp/smoke_three", "--limit", "3")
        self.assertEqual(smoke.limit, 3)
        self.assertTrue(self.args("--profile").profile)
        self.assertEqual(self.args("--prepare-backends").prepare_backends, [])
        self.assertEqual(self.args("--prepare-backends", "large", "hubert").prepare_backends, ["large", "hubert"])
        self.invalid("--prepare-backends", "--manifest", "/tmp/m")
        self.invalid("--profile", "--limit", "-1")

    def test_corpus_not_mean_sentence_wer(self):
        rows = [self.row("a", "A", "", "-5", 1.), self.row("b", "A B C D E F G H I", "A B C D E F G H I", "10", 3.)]
        report = evaluation.aggregate(rows)
        self.assertEqual(report["overall"]["wer_pct"], 10.)
        self.assertEqual(report["overall"]["words"], 10)
        self.assertEqual(report["overall"]["si_snri"], 2.)
        self.assertEqual(report["by_snr"]["-5"]["deletions"], 1)

    def test_alignment_counts(self):
        self.assertEqual(evaluation.alignment("A B C", "A X C D"),
                         dict(errors=2, words=3, substitutions=1, deletions=0, insertions=1))
        self.assertEqual(evaluation.alignment("", "A")["insertions"], 1)
        self.assertEqual(evaluation.alignment("A B", "")["deletions"], 2)

    def test_aggregate_rejects_inconsistent_quality(self):
        with self.assertRaises(ValueError):
            evaluation.aggregate([self.row("x", quality=float("nan"))])
        with self.assertRaises(ValueError):
            evaluation.aggregate([self.row("x"), self.row("y", quality=None)])
        row = self.row("x")
        row["errors"] = 5
        with self.assertRaises(ValueError):
            evaluation.aggregate([row])

    def test_clean_sisnri_not_claimed(self):
        report = evaluation.aggregate([self.row("a", snr="clean", quality=None)])
        self.assertIsNone(report["overall"]["si_snri"])
        self.assertIn("clean", report["by_snr"])

    def test_pair_alignment_rejects_wrong_identity(self):
        rows = [self.row("a")]
        reference = [self.row("a", hyp="A")]
        self.assertEqual(evaluation.pair_rows(rows, reference)["overall"]["relative_wer_reduction"], .5)
        for field, value in (("id", "b"), ("ref", "WRONG"), ("manifest_index", 1),
                             ("mixture_sha256", "wrong"), ("speech_sha256", "wrong"), ("snr_db", "5")):
            altered = [{**reference[0], field: value}]
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluation.pair_rows(rows, altered)
        with self.assertRaises(ValueError):
            evaluation.pair_rows(rows, reference * 2)

    def test_manifest_preserves_original_index_and_filters_twenty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            values = [dict(id=str(i), speech_audio="speech", music_audio="music", text="A", snr_db=snr)
                      for i, snr in enumerate((20, -5, 0, 20, 5, 10))]
            path.write_text("\n".join(json.dumps(row) for row in values))
            rows = evaluation.read_manifest(path)
            self.assertEqual([r[0] for r in rows], [1, 2, 4, 5])
            self.assertEqual([r[0] for r in evaluation.read_manifest(path, limit=2)], [1, 2])
            self.assertEqual(len(evaluation.read_manifest(path, "all")), 6)
            values[0]["id"] = "1"
            path.write_text("\n".join(json.dumps(row) for row in values))
            with self.assertRaises(ValueError):
                evaluation.read_manifest(path)

    def test_clean_manifest_does_not_require_music_or_snr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clean.jsonl"
            path.write_text(json.dumps(dict(id="a", speech_audio="s", text="A")))
            self.assertEqual(evaluation.read_manifest(path)[0][2], "clean")

    def test_clean_flag_overrides_valid_placeholder_music_and_snr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clean.jsonl"
            path.write_text(json.dumps(dict(id="a", speech_audio="s", text="A", clean=True,
                                            music_audio="valid_music", snr_db=20)))
            self.assertEqual(evaluation.read_manifest(path)[0][2], "clean")

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = evaluation.claim_output(Path(tmp) / "out")
            evaluation.json_new(out / "summary.json", {"original": 1})
            with self.assertRaises(FileExistsError):
                evaluation.claim_output(out)
            with self.assertRaises(FileExistsError):
                evaluation.json_new(out / "summary.json", {"new": 2})
            self.assertEqual(json.loads((out / "summary.json").read_text()), {"original": 1})

    def test_scratch_conv_metadata(self):
        saved = dict(model={}, args={"num_sources": 2}, provenance={"scratch": True, "steps": 12000})
        evaluation.validate_conv_checkpoint(saved)
        for bad in ({}, {**saved, "args": {"num_sources": 1}}, {**saved, "provenance": {}},
                    {**saved, "provenance": {"pretrained": True}},
                    {**saved, "provenance": {"source": "CONVTASNET_BASE_LIBRI2MIX"}}):
            with self.assertRaises(ValueError):
                evaluation.validate_conv_checkpoint(bad)

    def test_artifact_pin_rejects_changed_content_and_wrong_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_bytes(b"weight")
            pin = dict(kind="hubert", url="https://download.pytorch.org/model", bytes=6,
                       sha256=evaluation.sha_file(path), verification="fresh_official_https_sha256_pin")
            evaluation.validate_pin(pin, path, pin["url"], "hubert")
            with self.assertRaises(RuntimeError):
                evaluation.validate_pin(pin, path, "wrong-url", "hubert")
            path.write_bytes(b"tamper")
            with self.assertRaises(RuntimeError):
                evaluation.validate_pin(pin, path, pin["url"], "hubert")


if __name__ == "__main__":
    unittest.main()
