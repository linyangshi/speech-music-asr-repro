"""Local guard and metric tests; no GPU, weights, audio, or network required."""
import copy
from contextlib import redirect_stderr
import importlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/continuation"), str(ROOT / "scripts/generic_supplement_20261101")]
adapter = importlib.import_module("generic_evaluate_runtime_test")
ev = importlib.import_module("generic_evaluate")


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.protocols = {
            v: dict(
                architecture="full_v3", arm="harmonic_fc", variant=v, seed=3407,
                smoke=False, template_sha256=adapter.TEMPLATE, steps=20000, batch=12,
                seconds=3, precision="fp32", parameters=1213842, optimizer="AdamW",
                lr=3e-4, betas=[.9, .999], eps=1e-8, weight_decay=.01, snr=[-5, 0, 5, 10],
                active_threshold=.1, confidence_loss_weight=.1, underestimate_weight=1 if v == "sym" else 2,
                bounded_output=True, requires_extra_frontend_pass=False, frontend_gradients=False,
                deterministic_algorithms=True, cudnn_benchmark=False, tf32=False,
                reference_checkpoint_sha256=adapter.FRONTEND, reference_state_sha256=adapter.FRONTEND_STATE,
                manifests={key: adapter.MANIFESTS[key] for key in ("train", "dev")},
                frozen_sources=dict(source_bundle_sha256=adapter.SOURCE_BUNDLE,
                                    evaluator_sha256=adapter.EVALUATOR, frozen_sources={}),
                sources=dict(estimator=adapter.ESTIMATOR, data=adapter.ESTIMATOR_DATA, evaluator=adapter.EVALUATOR),
                data_gate_sha256="0" * 64, reference_inventory_sha256="1" * 64,
            )
            for v in adapter.VARIANTS
        }

    def validate(self, protocol, expected_variant, **changes):
        saved = {key: protocol[key] for key in ("architecture", "arm", "variant",
                                                "seed", "smoke", "template_sha256")}
        saved.update(step=20000, protocol_sha256="receipt")
        saved.update(changes)
        adapter.validate_protocol(saved, protocol, "receipt", expected_variant, 2026,
                                  self.protocols["sym"]["frozen_sources"])

    def test_existing_recipe_accepts_arbitrary_matched_seed(self):
        for variant, protocol in self.protocols.items():
            protocol["seed"] = 2026
            self.validate(protocol, variant)
        adapter.validate_match(self.protocols)

    def test_mismatched_checkpoint_metadata_rejected(self):
        protocol = self.protocols["sym"]
        protocol["seed"] = 2026
        for change in ({"seed": 42}, {"variant": "asym"}, {"step": 19999},
                       {"protocol_sha256": "other"}, {"template_sha256": "other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(protocol, "sym", **change)

    def test_wrong_recipe_or_unmatched_data_rejected(self):
        bad = copy.deepcopy(self.protocols["asym"])
        bad.update(seed=2026, underestimate_weight=1)
        with self.assertRaisesRegex(ValueError, "underestimate_weight"):
            self.validate(bad, "asym")
        self.protocols["asym"]["data_gate_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "not matched"):
            adapter.validate_match(self.protocols)

    def test_wrong_external_checkpoint_hash_rejected_before_loading(self):
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint.pt"
            checkpoint.write_bytes(b"not the frozen checkpoint")
            with self.assertRaisesRegex(ValueError, "file checksum"):
                adapter.load_predictor(ev, None, None, None, checkpoint, "f" * 64, "sym", 42, {})

    def test_base_transcript_is_required_but_output_hash_is_diagnostic(self):
        ref = dict(id="utterance", hyp="ARCHIVED", enhanced_sha256="old")
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            adapter.check_normal(ev, output, "dev", ref, "ARCHIVED", "new")
            with self.assertRaisesRegex(ValueError, "parity not relaxed"):
                adapter.check_normal(ev, output, "dev", ref, "DIFFERENT", "new")
            self.assertEqual(json.loads((output / "failure.json").read_text())["id"], "utterance")

    def test_runtime_reference_is_full_test_only_and_candidate_free(self):
        base = ["--root", "root", "--out", "out", "--test-normal-reference-only"]
        self.assertIsNone(adapter.parse_args(base + ["--split", "test"]).seed)
        for extra in ([], ["--split", "test", "--smoke"],
                      ["--split", "test", "--seed", "42"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                adapter.parse_args(base + extra)

    def test_runtime_normal_rejects_local_drift_but_audits_archived_drift(self):
        ref = dict(id="utterance", hyp="ARCHIVED", enhanced_sha256="old")
        row = dict(normal={"hyp": "CURRENT"}, normal_output_sha256="new")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            adapter.audit_test_normal(ev, dest, ref, row, copy.deepcopy(row))
            self.assertEqual(row["archived_normal_audit"], dict(
                transcript_exact=False, waveform_exact=False, archived_hyp="ARCHIVED"))
            changed = dict(row, normal_output_sha256="unexpected")
            with self.assertRaisesRegex(ValueError, "Same-runtime"):
                adapter.audit_test_normal(ev, dest, ref, changed, row)
            self.assertFalse(json.loads((dest / "failure.json").read_text())["waveform_exact"])

    def test_runtime_normal_checks_pinned_receipts_and_inputs(self):
        protocol = dict.fromkeys(adapter.RUNTIME_KEYS, "pinned")
        ref = dict(id="id", ref="YES", speech_sha256="speech", mixture_sha256="mix")
        row = dict(ref, normal={"hyp": "YES"}, normal_output_sha256="out")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            items = dest / "test_items.jsonl"
            items.write_text(json.dumps(row) + "\n")
            saved = dest / "protocol.json"
            saved.write_text(json.dumps(dict(protocol, normal_policy="runtime_reference_only", estimators={})))
            summary = dest / "summary.json"
            summary.write_text(json.dumps(dict(split="test", backend="base", mode="mixed", smoke=False,
                estimator_seed=None, all_identity_checks_passed=True, normal_policy="runtime_reference_only",
                items=1, items_file=items.name, items_sha256=ev.sha_file(items),
                protocol_sha256=ev.sha_file(saved))))
            digest = ev.sha_file(summary)
            self.assertEqual(adapter.load_runtime_reference(ev, dest, digest, protocol, [ref])[0], [row])
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                adapter.load_runtime_reference(ev, dest, "bad", protocol, [ref])
            with self.assertRaisesRegex(ValueError, "unexpected torch"):
                adapter.load_runtime_reference(ev, dest, digest, dict(protocol, torch="different"), [ref])
            with self.assertRaisesRegex(ValueError, "unexpected mixture_sha256"):
                adapter.load_runtime_reference(ev, dest, digest, protocol, [dict(ref, mixture_sha256="bad")])
            items.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "unexpected items_sha256"):
                adapter.load_runtime_reference(ev, dest, digest, protocol, [ref])

    def test_corpus_wer_and_paired_error_direction(self):
        rows = []
        for snr in adapter.SNRS:
            for reference in ("THE CAT SAT", "YES"):
                def decoded(hyp, si):
                    return dict(snr_db=snr, si_snr_improvement=si, **ev.alignment(reference, hyp))
                normal = "THE DOG SAT" if reference == "THE CAT SAT" else "NO WAY"
                rows.append(dict(snr_db=snr, normal=decoded(normal, 1),
                                 sym=decoded("YES YES", 2), asym=decoded(reference, 3)))
        class Bootstrap:
            @staticmethod
            def track_interval(items, before, after):
                return [len(items), before, after]
        groups = adapter.summarize(ev, Bootstrap, rows, clean=False)
        self.assertEqual(groups["all"]["metrics"]["asym"]["words"], 16)
        self.assertEqual(groups["all"]["metrics"]["normal"]["wer_pct"], 75.0)
        effect = groups["all"]["effects"]["asym_minus_sym"]
        self.assertLess(effect["wer_delta_pp"], 0)
        self.assertEqual(effect["si_snri_delta_db"], 1)
        self.assertEqual(effect["wer_delta_ci95_music_cluster"], [8, "sym", "asym"])
        self.assertEqual(groups["-5"]["metrics"]["asym"]["num_items"], 2)


if __name__ == "__main__":
    unittest.main()
