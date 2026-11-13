import csv
import json
from pathlib import Path
import tempfile
import unittest
from generic_fixed_metrics import audit, sha, RECOGNIZER


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.manifest = self.folder / "manifest.jsonl"
        self.manifest.write_text("\n".join(json.dumps({"id": str(i), "text": "A B", "snr_db": s})
                                           for i, s in enumerate((-5, 0, 5, 10))))
        self.rows = [{"id": str(i), "manifest_index": i, "snr_db": float(s), "ref": "A B",
                      **{k+"_"+field: value for k in ("clean", "mixed", "enhanced")
                         for field, value in (("hyp", "A C"), ("errors", 1), ("words", 2))}}
                     for i, s in enumerate((-5, 0, 5, 10))]
        self.provenance = {"manifest_sha256": sha(self.manifest), "checkpoint_sha256": "locked",
                           "loaded_recognizer_state_sha256": RECOGNIZER,
                           "args": {"limit": 0, "keep_snrs": "-5,0,5,10"}}
        self.summary = {"num_items": 4, "overall": {"enhanced": {"errors": 4, "words": 8}},
                        "by_snr": {str(s): {"enhanced": {"errors": 1, "words": 2}} for s in (-5, 0, 5, 10)}}

    def run_audit(self):
        with (self.folder / "per_utterance.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        (self.folder / "provenance.json").write_text(json.dumps(self.provenance))
        (self.folder / "summary.json").write_text(json.dumps(self.summary))
        return audit(self.folder, self.manifest, sha(self.manifest), "locked")

    def test_full_manifest_not_hardcoded_dev_count(self):
        value = self.run_audit()
        self.assertEqual(value["num_items"], 4)
        self.assertEqual(value["overall"]["wer_pct"], 50)
        self.assertEqual(value["overall"]["substitutions"], 4)

    def test_missing_duplicate_reordered_wrong_ref_and_counts_rejected(self):
        import copy
        original = copy.deepcopy(self.rows)
        variants = [original[:-1], [original[0], *original[0:3]], list(reversed(original))]
        for rows in variants:
            self.rows = rows
            with self.assertRaises(ValueError):
                self.run_audit()
        for key, value in (("ref", "A D"), ("enhanced_errors", 0), ("manifest_index", 7)):
            self.rows = copy.deepcopy(original)
            self.rows[0][key] = value
            with self.assertRaises(ValueError):
                self.run_audit()

    def test_changed_model_recognizer_or_subset_rejected(self):
        for key in ("checkpoint_sha256", "loaded_recognizer_state_sha256", "manifest_sha256"):
            old = self.provenance[key]
            self.provenance[key] = "changed"
            with self.assertRaises(ValueError):
                self.run_audit()
            self.provenance[key] = old
        self.provenance["args"]["limit"] = 4
        with self.assertRaises(ValueError):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
