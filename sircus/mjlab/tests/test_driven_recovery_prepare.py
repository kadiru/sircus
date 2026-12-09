"""CPU controls for bounded recovery proposals and immutable successful shots."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import driven_recovery_prepare as recovery
from sircus.mjlab.benchmark_verify import digest, sha
from sircus.mjlab.tests.test_driven_path_protocol import simple_manifest


def manifest():
    value = simple_manifest()
    value["request"].update(id="immutable-parent-04", values=[.59, .05, .4976, 22.33, .187],
        bucket_xy_m=[.9319, -.04985], board_heading_offset_deg=.1, board_twist_deg=-.2)
    value["targets"] = dict(release_center_m=[.59, .05, .72])
    value["fingerprint"] = digest({k: v for k, v in value.items() if k != "fingerprint"})
    return value


class RecoveryProposalTests(unittest.TestCase):
    def test_exact_menu_changes_only_tilt_and_gap_and_warm_starts_parent(self):
        original = manifest()
        before = copy.deepcopy(original)
        proposals = recovery.proposal_menu("04", original)
        self.assertEqual(len(proposals), 9)
        self.assertEqual(len({p["id"] for p in proposals}), 9)
        combinations = {(round(p["values"][3], 6), round(p["values"][4], 6)) for p in proposals}
        self.assertEqual(combinations, {(tilt, gap) for tilt in (21.33, 22.33, 23.33)
                                       for gap in (.197, .212, .227)})
        for proposal in proposals:
            recovery.assert_requested_change(original["request"], proposal)
            self.assertEqual(proposal["seed_q10"], original["request"]["selected_q10"])
            self.assertEqual(proposal["seed_q14"], original["request"]["selected_q14"])
        self.assertEqual(original, before)

    def test_substitution_or_accidental_scene_changes_are_rejected(self):
        original = manifest()["request"]
        proposal = recovery.proposal_menu("04", manifest())[0]
        for field in ("bucket_xy_m", "board_heading_offset_deg", "board_twist_deg", "values", "command_values"):
            altered = copy.deepcopy(proposal)
            if field == "bucket_xy_m": altered[field][0] += .001
            elif field == "values": altered[field][2] += .001
            elif field == "command_values": altered[field] = [0.] * 5
            else: altered[field] += .001
            with self.subTest(field=field), self.assertRaises(ValueError):
                recovery.assert_requested_change(original, altered)
        for index in (3, 4):
            altered = copy.deepcopy(proposal)
            altered["values"][index] += .0001
            with self.subTest(index=index), self.assertRaises(ValueError):
                recovery.assert_requested_change(original, altered)

    def test_control_does_not_relabel_or_mutate_the_authenticated_request(self):
        original = manifest()
        slot = recovery.control_slot(dict(case="04", manifest=original), "parent-control")
        self.assertEqual(slot["id"], "parent-04-r0")
        self.assertEqual(slot["manifest"], original)
        self.assertEqual(slot["manifest"]["request"]["id"], "immutable-parent-04")
        self.assertEqual(slot["parameters"]["release_center_m"], [.59, .05, .72])
        slot["manifest"]["request"]["values"][0] = 0
        self.assertEqual(original["request"]["values"][0], .59)

    def test_parent_physics_cannot_change_while_new_study_sources_can(self):
        binding = dict(common_physics_source_sha256={"model.py": "original"})
        recovery.verify_sources(binding, {"model.py": "original", "new-study.py": "new"})
        for observed in ({}, {"model.py": "changed"}):
            with self.assertRaises(ValueError):
                recovery.verify_sources(binding, observed)

    def test_gpu_visible_or_existing_output_never_starts_preparation(self):
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}):
            with self.assertRaisesRegex(ValueError, "CPU preparation"):
                recovery.prepare("missing/contract.json", "missing", "unused")


class RecoveryParentTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        def write(name, value):
            (root / name).write_text(json.dumps(value))
        contract = dict(fingerprint="frozen")
        write("contract.json", contract)
        records = []
        for index in range(1, 11):
            case = f"{index:02d}"
            for method in ("held", "driven"):
                records.append(dict(case=case, method=method, row=dict(native_release=True),
                    audit=dict(passed=True, invalid_physics=False,
                               capture=case in recovery.PRESERVED)))
        report = dict(status="completed", contract_sha256=sha(root / "contract.json"), records=records,
            native_identity={"exact": "runtime"}, common_physics_source_sha256={"physics": "same"},
            source_sha256_by_method={}, comparison={})
        write("report.json", report)
        write("audit.json", dict(status="passed", report_sha256=sha(root / "report.json"),
            contract_sha256=sha(root / "contract.json")))
        (root / "driven").mkdir()
        write("driven/started.json", dict(contract_sha256=sha(root / "contract.json"),
            motion_protocol={"substeps": 64}))
        return contract

    def test_parent_receipt_and_expected_outcomes_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract = self.fixture(root)
            with patch("sircus.mjlab.driven_motion_study.contract_at", return_value=contract):
                observed, binding = recovery.parent_inputs(root / "contract.json")
                self.assertEqual(observed, contract)
                self.assertEqual(binding["native_identity"], {"exact": "runtime"})
                report = json.loads((root / "report.json").read_text())
                report["records"][1]["audit"]["capture"] = False
                (root / "report.json").write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "independently audited"):
                    recovery.parent_inputs(root / "contract.json")
                audit = json.loads((root / "audit.json").read_text())
                audit["report_sha256"] = sha(root / "report.json")
                (root / "audit.json").write_text(json.dumps(audit))
                with self.assertRaisesRegex(ValueError, "outcomes"):
                    recovery.parent_inputs(root / "contract.json")


if __name__ == "__main__":
    unittest.main()
