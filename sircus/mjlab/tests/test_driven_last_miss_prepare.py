"""Bounded case-10 proposals cannot silently replace the source or target."""
import copy
import unittest
from unittest.mock import patch

from sircus.mjlab import driven_last_miss_prepare as prepare
from sircus.mjlab.benchmark_verify import digest
from sircus.mjlab.tests.test_driven_recovery_prepare import manifest


def original():
    result = manifest()
    result["request"].update(id="immutable-case10", values=[.6102, -.1268, .4462, 18.8568, .195],
        bucket_xy_m=[1.1648, .1342], board_heading_offset_deg=2.9173, board_twist_deg=8.1621)
    result["fingerprint"] = digest({k: v for k, v in result.items() if k != "fingerprint"})
    return result


class LastMissProposalTests(unittest.TestCase):
    def test_menu_is_exact_and_keeps_bucket_board_center_and_twist(self):
        source = original()
        before = copy.deepcopy(source)
        menu = prepare.proposal_menu(source)
        self.assertEqual(len(menu), 18)
        self.assertEqual(len({p["id"] for p in menu}), 18)
        self.assertEqual({(p["tilt_delta_deg"], p["drop_gap_delta_m"], p["heading_mode"]) for p in menu},
            {(t, g, h) for t in (0., 2., 4.) for g in (.020, .040, .060) for h in ("original", "bucket_facing")})
        for proposal in menu:
            self.assertRegex(proposal["id"] + "-b0", r"^[a-z0-9][a-z0-9-]{0,79}$")
            self.assertEqual(proposal["values"][:3], before["request"]["values"][:3])
            self.assertEqual(proposal["bucket_xy_m"], before["request"]["bucket_xy_m"])
            self.assertEqual(proposal["board_twist_deg"], 8.1621)
            self.assertEqual(proposal["board_heading_offset_deg"], 2.9173 if proposal["heading_mode"] == "original" else 0.)
            self.assertEqual(proposal["seed_q10"], before["request"]["selected_q10"])
            self.assertEqual(proposal["seed_q14"], before["request"]["selected_q14"])
            prepare.assert_exact_proposal(proposal, proposal)
        self.assertEqual(source, before)
        menu[0]["bucket_xy_m"][0] = 0.
        self.assertEqual(source, before)

    def test_prepared_request_must_keep_all_proposed_cartesian_fields(self):
        proposal = prepare.proposal_menu(original())[0]
        for field in ("values", "bucket_xy_m", "board_heading_offset_deg", "board_twist_deg", "command_values"):
            changed = copy.deepcopy(proposal)
            if field == "command_values":
                changed[field] = [0.] * 5
            elif isinstance(changed[field], list):
                changed[field][0] += .001
            else:
                changed[field] += .001
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare.assert_exact_proposal(proposal, changed)

    def test_gpu_visible_preparation_is_rejected_before_any_inputs(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(ValueError, "CPU preparation"):
                prepare.prepare("missing", "missing", "missing", "missing", "unused")


if __name__ == "__main__":
    unittest.main()
