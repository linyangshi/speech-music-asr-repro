"""Small regression checks; run with the remote verified torch environment."""
import unittest

import torch
from generic_condition_revision_eval import decision, signed_error


class RevisionChecks(unittest.TestCase):
    def test_decision_thresholds_and_ci(self):
        def classify(delta, interval):
            return decision(dict(wer_delta_pp=delta,wer_delta_ci95_track=interval),False)
        self.assertEqual(classify(-.5,[-.8,-.1])["rule"],"eligible_stage3")
        self.assertEqual(classify(-.5,[-.8,0])["rule"],"return_to_diagnostics")
        self.assertEqual(classify(-.2,[-.4,.1])["rule"],"best_variant_probe_only")
        self.assertEqual(classify(-.199,[-.4,-.1])["rule"],"return_to_diagnostics")
        self.assertFalse(classify(-1,[-2,-.1])["automatic_stage3"])
        self.assertTrue(decision(dict(wer_delta_pp=-1,wer_delta_ci95_track=[-2,-.1]),True)["diagnostic_only"])

    def test_activity_boundary_and_signed_sums(self):
        clean = torch.tensor([[[0.,.1,.2,.5]]])
        value = torch.tensor([[[.3,0.,.1,.8]]])
        result = signed_error(torch,value,clean)
        self.assertEqual(result["active"]["cells"],2)
        self.assertEqual(result["inactive"]["cells"],2)
        self.assertAlmostEqual(result["active"]["under_sum"],.1,places=6)
        self.assertAlmostEqual(result["active"]["over_sum"],.3,places=6)
        self.assertAlmostEqual(result["inactive"]["under_sum"],.1,places=6)
        self.assertAlmostEqual(result["inactive"]["over_sum"],.3,places=6)

    def test_bounded_ratio_not_clean_identity(self):
        # A destructive-phase cell has mix power below clean power.
        mix,clean = torch.tensor([1.,9.]),torch.tensor([4.,4.])
        clipped = torch.minimum(mix,clean)
        self.assertEqual((clean>mix).sum().item(),1)
        self.assertGreater((clipped-clean).square().sum().item(),0)
        self.assertTrue(torch.equal(mix*(clean/mix),clean))


if __name__=="__main__":
    unittest.main()
