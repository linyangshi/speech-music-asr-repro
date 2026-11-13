"""Standard-library fixtures for safe, continuously refreshed queue reports."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

import generic_report as report


def words_fixture(num_items=2096, errors=(10, 20, 30, 40), words=(100, 100, 100, 100)):
    by_snr = {str(snr): {"mixed": {"errors": n // 2, "words": n},
                         "enhanced": {"errors": e, "words": n}}
              for snr, e, n in zip(report.SNRS, errors, words)}
    return {"num_items": num_items, "keep_snrs": "-5,0,5,10", "by_snr": by_snr,
            "overall": {"mixed": {"errors": sum(n // 2 for n in words), "words": sum(words)},
                        "enhanced": {"errors": sum(errors), "words": sum(words), "wer": 0.999}}}


def quality_fixture():
    return {"num_items": 2096, "keep_snrs": "-5,0,5,10", "overall_si_snri": 7.5,
            "by_snr_si_snri": {str(s): 7.5 + i for i, s in enumerate(report.SNRS)}}


class WordValidationTests(unittest.TestCase):
    def test_wer_uses_total_token_counts_not_mean_rates(self):
        fixture = words_fixture(errors=(10, 20, 20, 20), words=(10, 100, 100, 100))
        normalized = report.normalize_words(fixture, 2096)
        self.assertAlmostEqual(normalized["wer_pct"], 100 * 70 / 310)
        self.assertNotAlmostEqual(normalized["wer_pct"], statistics.mean((100, 20, 20, 20)))
        self.assertAlmostEqual(normalized["relative_reduction_vs_mixture_pct"], 100 * (155 - 70) / 155)
        self.assertAlmostEqual(normalized["relative_reduction_vs_25_84_pct"],
                               100 * (25.84 - 100 * 70 / 310) / 25.84)

    def test_normalized_numeric_filter_and_keys(self):
        fixture = words_fixture()
        fixture["keep_snrs"] = [10, "0.0", -5, 5]
        fixture["by_snr"] = {str(float(k)): v for k, v in fixture["by_snr"].items()}
        normalized = report.normalize_words(fixture, 2096)
        self.assertIn("exact keep_snrs", normalized["filter_evidence"])
        self.assertEqual(normalized["wer_pct"], 25.0)

    def test_all_snr_filters_counts_and_ignores_contaminated_overall(self):
        fixture = words_fixture()
        fixture["keep_snrs"] = "all"
        fixture["num_items"] = 3096
        fixture["by_snr"]["20"] = {"mixed": {"errors": 1, "words": 10000},
                                     "enhanced": {"errors": 9999, "words": 10000}, "num_items": 1000}
        for snr in report.SNRS:
            fixture["by_snr"][str(snr)]["num_items"] = 524
        normalized = report.normalize_words(fixture, 2096)
        self.assertEqual(normalized["num_items"], 2096)
        self.assertEqual(normalized["wer_pct"], 25)
        self.assertEqual(normalized["mixture_wer_pct"], 50)
        self.assertNotIn("20", normalized["by_snr"])

    def test_all_snr_cannot_borrow_top_level_sample_count(self):
        fixture = words_fixture()
        fixture["keep_snrs"] = "all"
        fixture["by_snr"]["20"] = copy.deepcopy(fixture["by_snr"]["10"])
        with self.assertRaisesRegex(ValueError, "Cannot verify selected sample count"):
            report.normalize_words(fixture, 2096)

    def test_filtered_csv_can_verify_selected_sample_count(self):
        fixture = words_fixture()
        fixture["keep_snrs"] = "all"
        fixture["num_items"] = 2097
        fixture["by_snr"]["20"] = copy.deepcopy(fixture["by_snr"]["10"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "per_utterance.csv"
            path.write_text("snr_db\n" + "-5\n0\n5\n10\n" * 524 + "20\n", encoding="utf-8")
            self.assertEqual(report.normalize_words(fixture, 2096, path)["num_items"], 2096)

    def test_missing_filter_can_be_proven_by_four_snr_counts(self):
        fixture = words_fixture()
        fixture.pop("keep_snrs")
        self.assertEqual(report.normalize_words(fixture, 2096)["wer_pct"], 25)

    def test_invalid_or_missing_evidence_rejected(self):
        mutations = [lambda f: f.update(num_items=2095),
                     lambda f: f["by_snr"].pop("-5"),
                     lambda f: f["by_snr"]["0"]["enhanced"].pop("errors"),
                     lambda f: f["by_snr"]["0"]["enhanced"].update(words=0),
                     lambda f: f["by_snr"]["0"]["enhanced"].update(errors=-1),
                     lambda f: f["by_snr"]["0"]["enhanced"].update(errors=True),
                     lambda f: f["overall"]["enhanced"].update(errors=999),
                     lambda f: f.update(overall=[]),
                     lambda f: f["by_snr"]["0"].update(num_items=2096),
                     lambda f: f["by_snr"].update({"0.0": f["by_snr"]["0"]})]
        for mutate in mutations:
            fixture = words_fixture()
            mutate(fixture)
            with self.subTest(mutate=mutate), self.assertRaises((ValueError, TypeError)):
                report.normalize_words(fixture, 2096)

    def test_dev_requires_2163(self):
        with self.assertRaises(ValueError):
            report.normalize_words(words_fixture(), 2163)
        self.assertEqual(report.normalize_words(words_fixture(2163), 2163)["num_items"], 2163)

    def test_quality_supports_legacy_and_by_snr_names(self):
        fixture = quality_fixture()
        self.assertEqual(report.normalize_quality(fixture)["overall_si_snri"], 7.5)
        fixture["by_snr"] = {key: {"si_snri": value}
                             for key, value in fixture.pop("by_snr_si_snri").items()}
        self.assertEqual(report.normalize_quality(fixture)["by_snr"]["-5"], 7.5)
        fixture["num_items"] = 1
        with self.assertRaises(ValueError):
            report.normalize_quality(fixture)

    def test_quality_rejects_nonfinite_and_unweighted_all_snr_means(self):
        fixture = quality_fixture()
        fixture["overall_si_snri"] = float("nan")
        with self.assertRaises(ValueError):
            report.normalize_quality(fixture)

    def test_quality_all_snr_uses_sample_weights_not_average_of_snr_means(self):
        fixture = {"num_items": 2200, "keep_snrs": "all", "overall_si_snri": -999,
                   "by_snr": {str(s): {"si_snri": i + 1, "num_items": n}
                              for i, (s, n) in enumerate(zip(report.SNRS, (100, 200, 300, 1496)))}}
        fixture["by_snr"]["20"] = {"si_snri": -999, "num_items": 104}
        normalized = report.normalize_quality(fixture)
        self.assertAlmostEqual(normalized["overall_si_snri"], (100 + 400 + 900 + 4 * 1496) / 2096)
        fixture = quality_fixture()
        fixture["by_snr_si_snri"]["20"] = 99
        with self.assertRaises(ValueError):
            report.normalize_quality(fixture)


class ReportFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.queue = self.root / "queue"
        self.daily = self.root / "daily"
        self.queue.mkdir()
        self.jobs = []
        self.now = datetime(2026, 10, 24, 1, 2, 3, tzinfo=timezone.utc)

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def state(self):
        self.write_json(self.queue / "state.json", {
            "updated_at": "2026-10-23T23:59:00+08:00", "status": "running", "jobs": self.jobs,
            "hostname": "rented-compute-node",
            "gpu_snapshot": [{"index": 0, "memory_used": 1200, "utilization": 80, "pids": [123]}]})

    def add_run(self, seed, variant, wer=20, status="complete", denominator=1000):
        out = f"runs/{seed}_{variant}"
        job = {"tag": f"{seed}_{variant}", "kind": "stage2", "seed": seed, "variant": variant,
               "status": status, "out_dir": out, "depends": [f"stage1_{seed}"],
               "phase": "done", "pid": None, "gpu": 0}
        self.jobs.append(job)
        for split, count in (("dev", 2163), ("test", 2096)):
            fixture = words_fixture(count, errors=(round(wer * denominator / 100),) * 4,
                                    words=(denominator,) * 4)
            self.write_json(self.root / (out + f"_{split}_words") / "summary.json", fixture)
        self.write_json(self.root / (out + "_test_quality") / "summary.json", quality_fixture())
        return job

    def build(self):
        self.state()
        return report.build_report(self.root, "queue", now=self.now)

    def test_missing_state_and_missing_outputs_stay_pending(self):
        missing = report.build_report(self.root, "queue", now=self.now)
        self.assertEqual(len(missing["results"]), 18)
        self.assertTrue(missing["warnings"])
        self.assertTrue(all(r["status"] == "pending" for r in missing["results"]))
        self.assertIn("Execution host (state.hostname): unknown", report.render_markdown(missing))
        self.jobs.append({"tag": "missing", "kind": "stage2", "seed": 3407,
                          "variant": "baseline", "status": "complete", "out_dir": "runs/missing"})
        built = self.build()
        result = built["results"][0]
        self.assertEqual(result["status"], "pending")
        self.assertTrue(all(e["metrics"] is None for e in result["evaluations"].values()))
        self.assertIn("pending", report.render_markdown(built))

    def test_running_failed_and_partial_do_not_count_as_completed(self):
        for seed, status in ((3407, "running"), (2026, "failed"), (42, "complete")):
            self.add_run(seed, "baseline", status=status)
        (self.root / "runs/42_baseline_test_quality/summary.json").unlink()
        built = self.build()
        self.assertEqual(built["seed_aggregates"]["baseline"]["complete_seeds"], [])
        rows = [r for r in built["results"] if r["variant"] == "baseline"]
        self.assertEqual([r["status"] for r in rows], ["pending", "failed", "pending"])

    def test_invalid_summary_does_not_crash_or_publish_metrics(self):
        self.add_run(3407, "baseline")
        path = self.root / "runs/3407_baseline_test_words/summary.json"
        path.write_text('{"num_items": NaN}', encoding="utf-8")
        built = self.build()
        self.assertEqual(built["results"][0]["status"], "invalid")
        self.assertIn("Nonfinite", built["results"][0]["evaluations"]["test"]["error"])
        self.assertIn("| 3407 | baseline | invalid | pending", report.render_markdown(built))

    def test_two_seeds_have_no_mean_or_sd(self):
        for seed in report.SEEDS[:2]:
            self.add_run(seed, "baseline", 22)
            self.add_run(seed, "harmonic", 20)
        built = self.build()
        self.assertIsNone(built["seed_aggregates"]["baseline"]["metrics"]["test_wer_pct"]["mean"])
        pair = built["paired_differences"]["baseline_minus_harmonic"]
        self.assertEqual(pair["n"], 2)
        self.assertIsNone(pair["mean"])
        self.assertIsNone(pair["sample_sd"])

    def test_three_paired_seeds_use_seed_mean_and_sample_sd(self):
        for i, seed in enumerate(report.SEEDS):
            base = (24, 22, 23)[i]
            for variant, value in (("baseline", base), ("harmonic", (23, 19, 21)[i]),
                                   ("full", base - 2), ("linear", base + 1),
                                   ("shuffled", base + 2), ("ordinary", base + 3)):
                self.add_run(seed, variant, value, denominator=(100, 1000, 10000)[i])
        built = self.build()
        aggregate = built["seed_aggregates"]["baseline"]["metrics"]["test_wer_pct"]
        self.assertEqual(aggregate["mean"], 23)
        self.assertEqual(aggregate["sample_sd"], 1)
        pair = built["paired_differences"]["baseline_minus_harmonic"]
        self.assertEqual(pair["by_seed"], {"3407": 1, "2026": 3, "42": 2})
        self.assertEqual(pair["mean"], 2)
        self.assertEqual(pair["sample_sd"], 1)
        self.assertEqual(built["paired_differences"]["baseline_minus_full"]["mean"], 2)
        self.assertEqual(built["paired_differences"]["linear_minus_harmonic"]["mean"], 3)
        self.assertEqual(built["paired_differences"]["shuffled_minus_harmonic"]["mean"], 4)
        self.assertEqual(built["paired_differences"]["ordinary_minus_harmonic"]["mean"], 5)
        self.assertTrue(all(r["status"] == "complete" for r in built["results"]))

    def test_three_complete_but_mismatched_references_do_not_form_three_pairs(self):
        for seed in report.SEEDS:
            self.add_run(seed, "baseline", 22)
            self.add_run(seed, "harmonic", 20, denominator=2000 if seed == 42 else 1000)
        pair = self.build()["paired_differences"]["baseline_minus_harmonic"]
        self.assertEqual(pair["n"], 2)
        self.assertIsNone(pair["mean"])
        self.assertIn("42", pair["issues"][0])

    def test_duplicate_jobs_are_not_selected_by_best_test_score(self):
        job = self.add_run(3407, "baseline", 22)
        self.jobs.append(dict(job, tag="duplicate"))
        built = self.build()
        rows = [r for r in built["results"] if r["seed"] == 3407 and r["variant"] == "baseline"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["status"] == "invalid" for r in rows))
        self.assertEqual(built["seed_aggregates"]["baseline"]["complete_seeds"], [])

    def test_audit_and_training_evidence_are_reported(self):
        job = self.add_run(3407, "baseline")
        self.jobs.append({"tag": "audit", "kind": "audit", "status": "complete", "out_dir": "queue/audit.json"})
        self.write_json(self.queue / "audit.json", {
            "first_numeric_divergence": {"grad_norm": {"step": 0}},
            "conclusion": {"confirmed": ["Same saved seed"], "not_established": ["Causal attribution"]},
            "current_data": {"test": {"num_items": 2096, "sha256": "abc", "audio_hash_scope": "sample only"}}})
        self.write_json(self.root / job["out_dir"] / "provenance.json", {"strict_determinism": True})
        built = self.build()
        self.assertEqual(len(built["audit"]), 1)
        markdown = report.render_markdown(built)
        for text in ("Causal attribution", "sample only", "strict_determinism", "1200", "3000", "6000"):
            self.assertIn(text, markdown)

    def test_controller_progress_shows_real_steps_loss_peak_and_batch(self):
        job = self.add_run(3407, "baseline", status="running")
        job.update(phase="train", progress={"step": 99, "steps_total": 3000, "loss": 0.00123456,
                    "elapsed_seconds": 123.5, "effective_batch_size": 12, "peak_allocated_mib": 4321.5})
        self.write_json(self.root / job["out_dir"] / "progress.json",
                        {"step": 0, "steps_total": 3000, "loss": 99})
        built = self.build()
        progress = built["queue"]["jobs"][0]["progress_summary"]
        self.assertEqual(progress["completed_steps"], 100)
        self.assertEqual(progress["source"], "state.jobs.progress")
        markdown = report.render_markdown(built)
        self.assertIn("| 3407_baseline | train | 100 / 3000 | 0.00123456 | 4321.500 | 123.500 | 12.000 |", markdown)
        self.assertEqual(built["results"][0]["status"], "pending")

    def test_progress_file_fallback_zero_step_and_invalid_progress(self):
        job = self.add_run(3407, "baseline", status="running")
        self.write_json(self.root / job["out_dir"] / "progress.json",
                        {"step": 0, "steps_total": 3000, "loss": 0, "peak_allocated_mib": 0})
        built = self.build()
        progress = built["queue"]["jobs"][0]["progress_summary"]
        self.assertEqual(progress["completed_steps"], 1)
        self.assertEqual(progress["source"], "out_dir/progress.json")
        self.assertEqual(progress["loss"], 0)
        job["progress"] = {"step": 3000, "steps_total": 3000, "loss": 0.1}
        built = self.build()
        self.assertEqual(built["queue"]["jobs"][0]["progress_summary"]["status"], "invalid")
        self.assertIn("Completed steps exceed", report.render_markdown(built))

    def test_fixed_evidence_paths_cpu_repeat_checks_and_historical_audit(self):
        self.write_json(self.queue / "evidence/historical_audit.json", {
            "config_differences": {"out_dir": ["old_a", "old_b"]},
            "first_numeric_divergence": {"grad_norm": {"step": 0}, "loss": {"step": 1}},
            "conclusion": {"confirmed": ["Historical gradient differs"],
                           "not_established": ["Unique historical cause"]},
            "historical_runs": [{"tag": "old_a", "checkpoint_sha256": "abc",
                                 "_test_words_num_items": 2620}]})
        cpu = {"initial_equal": True, "final_equal": True, "history_equal": True,
               "optimizer_equal": True, "rng_equal": True, "parameters_changed": True,
               "steps": 3, "arch": "mp_full", "passed": True,
               "scope": "CPU current source/environment only; no historical unique-cause or CUDA inference"}
        path = self.queue / "evidence/cpu_repeat_result.json"
        self.write_json(path, cpu)
        built = self.build()
        self.assertEqual(built["reproducibility"][0]["status"], "passed")
        self.assertEqual(built["reproducibility"][0]["evidence"]["steps"], 3)
        markdown = report.render_markdown(built)
        for text in ("evidence/historical_audit.json", "Historical gradient differs", "Unique historical cause",
                     "evidence/cpu_repeat_result.json", "Architecture: mp_full; steps: 3",
                     "optimizer_equal=True", "rng_equal=True", "parameters_changed=True", "not CUDA repeatability"):
            self.assertIn(text, markdown)
        self.assertTrue(all(r["status"] == "pending" for r in built["results"]))
        cpu["optimizer_equal"] = False
        self.write_json(path, cpu)
        self.assertEqual(self.build()["reproducibility"][0]["status"], "failed_or_incomplete")
        cpu.pop("optimizer_equal")
        self.write_json(path, cpu)
        self.assertEqual(self.build()["reproducibility"][0]["status"], "failed_or_incomplete")

    def test_outputs_fixed_daily_date_actual_refresh_time_and_preservation(self):
        self.add_run(3407, "baseline")
        self.state()
        self.daily.mkdir()
        path = self.daily / "2026-10-23.md"
        prefix, suffix = "human before\r\n\r\n", "\r\nhuman after\r\n"
        path.write_bytes((prefix + report.DAILY_BEGIN + "\nold section\n" + report.DAILY_END + suffix).encode())
        built = report.generate_report(self.root, "queue", self.daily, now=self.now)
        first = path.read_bytes()
        self.assertTrue(first.startswith(prefix.encode()))
        self.assertTrue(first.endswith(suffix.encode()))
        self.assertNotIn(b"old section", first)
        self.assertIn(b"2026-10-24T01:02:03+00:00", first)
        self.assertFalse((self.daily / "2026-10-24.md").exists())
        self.assertEqual(json.loads((self.queue / "summary.json").read_text()), built)
        report.generate_report(self.root, str(self.queue), self.daily, now=self.now)
        self.assertEqual(first, path.read_bytes())
        self.assertEqual(first.count(report.DAILY_BEGIN.encode()), 1)
        for value in (b"20.24", b"19.94", b"19.86", b"NOT new results", b"Historical reference 2"):
            self.assertIn(value, first)

    def test_daily_append_without_marker_retains_existing_bytes(self):
        self.daily.mkdir()
        path = self.daily / "2026-10-23.md"
        existing = b"unmanaged\r\nother report without final newline"
        path.write_bytes(existing)
        report.update_daily(path, "new")
        self.assertTrue(path.read_bytes().startswith(existing))
        report.update_daily(path, "updated")
        self.assertTrue(path.read_bytes().startswith(existing))
        self.assertNotIn(b"\nnew\n", path.read_bytes())

    def test_malformed_markers_are_not_overwritten(self):
        self.daily.mkdir()
        path = self.daily / "2026-10-23.md"
        for text in (report.DAILY_BEGIN, report.DAILY_END + report.DAILY_BEGIN,
                     report.DAILY_BEGIN * 2 + report.DAILY_END):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                report.update_daily(path, "replacement")
            self.assertEqual(path.read_text(), text)

    def test_cli_relative_and_absolute_paths_and_no_daily(self):
        self.state()
        for queue_arg in ("queue", str(self.queue)):
            proc = subprocess.run([sys.executable, "-B", str(Path(report.__file__)),
                                   "--root", str(self.root), "--queue-dir", queue_arg,
                                   "--daily-dir", str(self.daily), "--no-daily"],
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIsNone(json.loads(proc.stdout)["daily"])
        self.assertTrue((self.queue / "summary.json").is_file())
        self.assertTrue((self.queue / "summary.md").is_file())
        markdown = (self.queue / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Execution host (state.hostname): rented-compute-node", markdown)
        self.assertIn(str(self.root), markdown)
        self.assertFalse(self.daily.exists())


if __name__ == "__main__":
    unittest.main()
