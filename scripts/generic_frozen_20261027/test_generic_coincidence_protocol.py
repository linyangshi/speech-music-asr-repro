import unittest
from unittest.mock import patch

import generic_coincidence as campaign
import generic_queue as queue


class ProtocolTests(unittest.TestCase):
    def test_bounded_dev_only_matched_budget(self):
        jobs = campaign.base.build_jobs()
        self.assertEqual(len(jobs), 5)
        self.assertEqual(list(campaign.VARIANTS), ["ordinary_coincidence", "harmonic_coincidence",
                                                 "shuffled_coincidence", "arithmetic_coincidence"])
        self.assertEqual(campaign.PARAMETERS, 118146)
        self.assertEqual(len({j["init_checkpoint"] for j in jobs[1:]}), 1)
        self.assertEqual({j["seed"] for j in jobs}, {3407})
        for job in jobs[1:]:
            phases = campaign.base.commands(job)
            self.assertEqual([x[0] for x in phases], ["train", "dev_words", "verify_dev"])
            command = phases[0][1]
            for flag, value in (("--steps", "3000"), ("--lr", "3e-5"), ("--batch-size", "12"),
                                ("--seconds", "3"), ("--seed", "3407")):
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertTrue(all(queue.MANIFESTS["test"] not in cmd for _, cmd in phases))
        history = [{name + "_" + metric: 1 for name in ("harmonic_gain", "harmonic_bias", "pitch_projection")
                    for metric in ("max_change", "gradient_norm")}]
        with patch.object(campaign, "original_compare_pair", return_value={"checks": {}}) as compare, \
                patch.object(campaign.base, "read_json", return_value=history):
            campaign.compare_pair("a", "b", "cpu")
            compare.assert_called_once_with("a", "b", "cpu", expected_parameters=118146)

    def test_report_block_preserves_all_history(self):
        from generic_coincidence_records import START, END, replace
        old = "# report\nnegative result 20.2671\npositive result 20.0721\n"
        new = replace(old, START + "\nnew\n" + END)
        updated = replace(new, START + "\nupdated\n" + END)
        self.assertIn("negative result 20.2671", updated)
        self.assertIn("positive result 20.0721", updated)
        self.assertNotIn("\nnew\n", updated)
        self.assertEqual(updated.count(START), 1)


if __name__ == "__main__":
    unittest.main()
