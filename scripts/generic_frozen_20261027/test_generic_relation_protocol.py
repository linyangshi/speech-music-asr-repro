import unittest
from unittest.mock import patch

import generic_relation as campaign
import generic_queue as queue


class ProtocolTests(unittest.TestCase):
    def test_fixed_four_tasks_and_shared_parent(self):
        jobs = campaign.base.build_jobs()
        self.assertEqual(len(jobs), 5)
        self.assertEqual(len({j["init_checkpoint"] for j in jobs[1:]}), 1)
        self.assertEqual({j["seed"] for j in jobs}, {3407})
        self.assertEqual(list(campaign.VARIANTS), ["ordinary_relation", "harmonic_relation",
                                                 "shuffled_relation", "collapsed_relation"])
        self.assertEqual(campaign.PROTOCOL["trainable_parameters"], 118308)
        for job in jobs[1:]:
            phases = campaign.base.commands(job)
            self.assertEqual([p[0] for p in phases], ["train", "dev_words", "verify_dev"])
            command = phases[0][1]
            for flag, value in (("--steps", "3000"), ("--lr", "3e-5"), ("--batch-size", "12"),
                                ("--seconds", "3"), ("--seed", "3407")):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertNotIn("--music-weight", command)
            self.assertNotIn("--amp", command)
            self.assertTrue(all(queue.MANIFESTS["test"] not in cmd for _, cmd in phases))

    def test_repeat_gate_count_is_new_count_not_old(self):
        history = [{"relation_" + layer + "_" + metric: 1 for layer in ("first", "output")
                    for metric in ("max_change", "gradient_norm")}]
        with patch.object(campaign, "original_compare_pair", return_value={"passed": True, "checks": {}}) as compare, \
                patch.object(campaign.base, "read_json", return_value=history):
            campaign.compare_pair("a", "b", "cpu")
            compare.assert_called_once_with("a", "b", "cpu", expected_parameters=118308)

    def test_idle_continuous_and_foreign_process_block(self):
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
        for cards in ([], [{"uuid": "gpu", "pids": [123]}]):
            with self.assertRaises(RuntimeError):
                campaign.wait_for_idle("gpu", snapshot=lambda: cards)

    def test_report_preserves_old_sections(self):
        from generic_relation_records import replace, START, END
        old = "# title\nold unfavorable result\n"
        new = replace(old, START + "\nnew\n" + END)
        updated = replace(new, START + "\nupdated\n" + END)
        self.assertIn("old unfavorable result", updated)
        self.assertNotIn("\nnew\n", updated)
        self.assertEqual(updated.count(START), 1)


if __name__ == "__main__":
    unittest.main()
