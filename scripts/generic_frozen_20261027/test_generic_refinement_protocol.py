import unittest
from unittest.mock import patch

import generic_refinement as campaign
import generic_queue as queue


class ProtocolTests(unittest.TestCase):
    def test_fixed_four_tasks_and_shared_parent(self):
        jobs = campaign.base.build_jobs()
        self.assertEqual(len(jobs), 5)
        self.assertEqual(len({j["init_checkpoint"] for j in jobs[1:]}), 1)
        self.assertEqual({j["seed"] for j in jobs}, {3407})
        self.assertEqual(list(campaign.VARIANTS), ["ordinary_contrast", "harmonic_contrast",
                                                 "ordinary_persistent", "harmonic_persistent"])
        for job in jobs[1:]:
            phases = campaign.base.commands(job)
            self.assertEqual([p[0] for p in phases], ["train", "dev_words", "verify_dev"])
            command = phases[0][1]
            for flag, value in (("--steps", "3000"), ("--lr", "3e-5"), ("--batch-size", "12"),
                                ("--seconds", "3"), ("--seed", "3407")):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertNotIn("--music-weight", command)
            self.assertNotIn("--amp", command)
            self.assertEqual(phases[1][1][phases[1][1].index("--manifest") + 1], queue.MANIFESTS["dev"])
            self.assertTrue(all(queue.MANIFESTS["test"] not in cmd for _, cmd in phases))

    def test_idle_requires_continuous_stability(self):
        now = [0]
        def sleep(seconds):
            now[0] += seconds
        def snapshot():
            return [{"uuid": "gpu", "pids": [], "memory_used": 11,
                     "utilization": 70 if now[0] < 4 else 0}]
        with patch.object(queue, "free_gpu", lambda c: c["utilization"] < 10):
            campaign.wait_for_idle("gpu", snapshot=snapshot, clock=lambda: now[0], sleep=sleep,
                                   stable_seconds=6, timeout_seconds=20)
        self.assertGreaterEqual(now[0], 10)

    def test_foreign_process_and_missing_gpu_stop(self):
        for cards in ([], [{"uuid": "gpu", "pids": [123]}]):
            with self.assertRaises(RuntimeError):
                campaign.wait_for_idle("gpu", snapshot=lambda: cards)

    def test_timeout_never_launches_on_busy_card(self):
        now = [0]
        def sleep(seconds):
            now[0] += seconds
        with patch.object(queue, "free_gpu", lambda c: False):
            with self.assertRaises(TimeoutError):
                campaign.wait_for_idle("gpu", snapshot=lambda: [{"uuid": "gpu", "pids": []}],
                                       clock=lambda: now[0], sleep=sleep, timeout_seconds=4)

    def test_report_preserves_existing_sections(self):
        from generic_refinement_records import replace, START, END
        old = "# report\n\n<!-- old -->\nold results\n"
        new = replace(old, START + "\nnew\n" + END)
        self.assertIn("old results", new)
        self.assertEqual(new.count(START), 1)
        updated = replace(new, START + "\nupdated\n" + END)
        self.assertIn("old results", updated)
        self.assertNotIn("\nnew\n", updated)


if __name__ == "__main__":
    unittest.main()
