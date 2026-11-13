import copy
import json
from pathlib import Path
import tempfile
import unittest

import generic_aligned as campaign
from generic_aligned_records import publish_records, render_html
from generic_pair_metrics import alignment, compare


class ProtocolTests(unittest.TestCase):
    def test_four_only_independent_same_parent_and_fail_closed_chain(self):
        jobs = campaign.build_jobs()
        self.assertEqual(len(jobs), 5)
        self.assertEqual([j["variant"] for j in jobs[1:]], ["ordinary_late", "harmonic_late", "ordinary_mid", "harmonic_mid"])
        for previous, job in zip(jobs, jobs[1:]):
            self.assertEqual(job["depends"], [previous["tag"]])
            self.assertEqual(job["init_checkpoint"], campaign.PARENT)
            self.assertEqual(job["seed"], 3407)
            phases = campaign.commands(job)
            self.assertEqual([p for p, cmd in phases], ["train", "dev_words", "verify_dev"])
            args = phases[0][1]
            for name, value in (("--steps", "3000"), ("--batch-size", "12"), ("--seconds", "3"), ("--lr", "3e-5")):
                self.assertEqual(args[args.index(name)+1], value)
            self.assertTrue(all("test" not in arg for _, cmd in phases for arg in cmd))
            self.assertTrue(all("asr" not in Path(cmd[2]).name.lower() for _, cmd in phases if cmd[1] == "-u"))

    def test_four_gpu_repeats_and_four_representative_benchmarks(self):
        phases = campaign.commands(campaign.build_jobs()[0])
        self.assertEqual(len(phases), 12)
        for name, cmd in phases:
            self.assertEqual(cmd[cmd.index("--steps")+1], "110" if name.endswith("benchmark") else "10")
            self.assertEqual(cmd[cmd.index("--batch-size")+1], "12")
            self.assertEqual(cmd[cmd.index("--manifest")+1], campaign.queue.GATE_MANIFEST)
        self.assertEqual(campaign.queue.__file__, campaign.__file__)

    def test_alignment_examples(self):
        result = alignment("a b c", "a x c z")
        self.assertEqual(result, {"errors": 2, "words": 3, "substitutions": 1, "deletions": 0, "insertions": 1})
        self.assertEqual(alignment("a b", "")["deletions"], 2)
        self.assertEqual(alignment("", "a b")["insertions"], 2)
        self.assertEqual(alignment("a b", "a b")["errors"], 0)

    def test_comparison_checks_identity_and_sign(self):
        a = {"identity_sha256": "a", "manifest_sha256": "m", "recognizer_sha256": "r",
             "overall": {"errors": 10, "words": 100, "wer_pct": 10.},
             "by_snr": {"0": {"errors": 10, "words": 100, "wer_pct": 10.}}}
        b = copy.deepcopy(a)
        b["overall"] = {"errors": 20, "words": 100, "wer_pct": 20.}
        b["by_snr"]["0"] = b["overall"]
        result = compare(a, b)
        self.assertEqual(result["candidate_minus_reference_pp"], -10)
        self.assertEqual(result["relative_wer_reduction_pct"], 50)
        b["recognizer_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_reporting_preserves_history_and_deduplicates_daily(self):
        jobs = campaign.build_jobs()
        snapshot = {"captured_at": "2026-10-24T14:00:00+08:00", "protocol": {**campaign.PROTOCOL, "source_bundle_sha256": "s"},
                    "state": {"status": "running", "jobs": jobs}, "runs": {}, "gates": {},
                    "summary": {"test_evaluated": False, "results": [
                        {"tag": j["tag"], "variant": j["variant"], "status": "pending", "dev": None} for j in jobs[1:]]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            md = path / "背景音乐语音识别方法实验.md"
            page = md.with_suffix(".html")
            md.write_text("# Report\nKEEP negative results\n")
            page.write_text("<html><body>KEEP negative results</body></html>")
            publish_records(snapshot, path)
            first = (path / "2026-10-24_实验日报.md").read_text()
            snapshot["captured_at"] = "2026-10-24T14:01:00+08:00"
            publish_records(snapshot, path)
            self.assertEqual(first, (path / "2026-10-24_实验日报.md").read_text())
            self.assertIn("KEEP negative results", md.read_text())
            self.assertIn("KEEP negative results", page.read_text())
            self.assertIn("<table>", page.read_text())
            snapshot["captured_at"] = "2026-10-24T13:00:00+08:00"
            with self.assertRaises(ValueError):
                publish_records(snapshot, path)


if __name__ == "__main__":
    unittest.main()
