import unittest
import generic_fixed as fixed


class ProtocolTests(unittest.TestCase):
    def test_one_train_followed_by_locked_test_for_all_models(self):
        jobs = fixed.build_jobs()
        self.assertEqual(len(jobs), 2)
        self.assertEqual([j["seed"] for j in jobs], [3407, 3407])
        commands = fixed.commands(jobs[1])
        self.assertEqual([phase for phase, _ in commands[:3]], ["train", "freeze_all_models", "shuffled_dev_words"])
        self.assertEqual(len(commands), 9)
        for name in ("harmonic", "ordinary", "shuffled"):
            self.assertIn(name+"_test_words", dict(commands))
            self.assertIn(name+"_test_quality", dict(commands))

    def test_matched_budget_and_generic_script_name(self):
        command = fixed.commands(fixed.build_jobs()[1])[0][1]
        for key, value in (("--batch-size", "12"), ("--seconds", "3"), ("--steps", "3000"),
                           ("--seed", "3407"), ("--lr", "3e-5"), ("--arch", "phase_fixed_shuffled")):
            self.assertEqual(command[command.index(key)+1], value)
        self.assertTrue(command[2].endswith("generic_fixed_training.py"))
        self.assertEqual(fixed.queue.QUEUE, fixed.QUEUE)
        self.assertEqual(fixed.queue.__file__, fixed.__file__)
        self.assertEqual(fixed.PROTOCOL["trainable_parameters"], 118146)


if __name__ == "__main__":
    unittest.main()
