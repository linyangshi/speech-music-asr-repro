import unittest
from unittest.mock import patch

import generic_validate_pipeline as pipeline


class LegacyDeviceTests(unittest.TestCase):
    def test_cpu_comparison_stays_cpu_on_a_cuda_host_and_restores_detection(self):
        argument = object()
        observed = []

        def train(args):
            self.assertIs(args, argument)
            observed.append(pipeline.torch.cuda.is_available())

        with patch.object(pipeline.torch.cuda, "is_available", return_value=True):
            with patch.object(pipeline.runner.legacy, "train", side_effect=train):
                pipeline.legacy_cpu_train(argument)
            self.assertTrue(pipeline.torch.cuda.is_available())
        self.assertEqual(observed, [False])


if __name__ == "__main__":
    unittest.main()
