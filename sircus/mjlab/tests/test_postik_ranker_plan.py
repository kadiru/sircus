"""Post-IK ranking cannot manufacture a command or lose current setup proofs."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import postik_ranker_plan as plan


def fixture(count=2, current_index=0, *, mode="reference"):
    layout = dict(id="p0", bucket_xy_m=[.5, -.2], stratum="center", split="test")
    namespace = "resolutions" if mode == "reference" else "direct-contexts"
    requests = []
    for index in range(count):
        requests.append(dict(id=f"p0-c{index}", context_id="p0", native_prepared=True,
            method="direct", intended_route="direct", bucket_xy_m=[.5, -.2],
            values=[.1, -.2, .3, 28., .4+.01*index],
            board_heading_offset_deg=0., board_twist_deg=135.,
            selected_q10=[.01*index]*6, selected_q14=[1.]*6,
            context_resolution_file=f"{namespace}/p{index}.json",
            context_resolution_sha256="a"*64,
            prepared_connection_file=f"connections/p{index}.json",
            prepared_connection_sha256="b"*64,
            release_provenance=dict(original=True), arm_gripper_angle=1.5))
    request = None if not requests else dict(deepcopy(requests[current_index]),
        id="p0-warm_early", method="warm_early", stratum="center")
    choice = dict(id="p0-warm_early", method="warm_early", context_id="p0",
        bucket_xy_m=[.5, -.2], stratum="center", request=request,
        intended_route="direct" if request else None,
        prediction=dict(score_m=.01, direct=dict(arm_clearance_m=.01)) if request else None,
        available_routes=["direct"] if request else [], checked_proposals=count,
        ranked_proposal_ids=[r["id"] for r in requests], candidate_pool="neural_checked")
    return dict(layout=layout, status="completed", choice=choice, request_wall_s=2.5,
        plan=dict(neural=dict(admitted=requests), branches=dict(admitted=[])))


class Ranker:
    def __init__(self): self.calls = []
    def predict(self, request):
        self.calls.append(request["id"])
        return dict(score_m=.02, direct=dict(arm_clearance_m=-.1),
                    predicted_route="direct", board_launch_m=[.1, -.2, .3],
                    board_velocity_m_s=[1., 0., .5], table_contact_m=None, table=None)


class PostIKPlanTests(unittest.TestCase):
    def select(self, current, probabilities=None, **kwargs):
        probabilities = probabilities or {"p0-c0": .3, "p0-c1": .8}
        ranker = Ranker()
        with patch("sircus.mjlab.postik_ranker_model.feature", return_value=[1., 2.]), \
             patch("sircus.mjlab.postik_ranker_model.predict",
                   side_effect=lambda model, r, p: dict(capture_probability=probabilities[r["id"]])):
            selected = plan.rerank_current(current, {"frozen": True}, ranker,
                                           clock=iter([10., 10.25]).__next__, **kwargs)
        return selected, ranker

    def test_selects_same_pool_and_keeps_all_physical_fields(self):
        current = fixture(mode="direct_first")
        before = deepcopy(current)
        selected, ranker = self.select(current)
        self.assertEqual(current, before)
        self.assertEqual(ranker.calls, ["p0-c0", "p0-c1"])
        self.assertEqual(selected["selected_source_candidate_id"], "p0-c1")
        self.assertTrue(selected["changed_choice"])
        self.assertEqual(selected["extra_setup_checks"], 0)
        self.assertFalse(selected["selection_uses_native_outcomes"])
        self.assertEqual(selected["timing"]["shared_current_request_s"], 2.5)
        self.assertEqual(selected["timing"]["rerank_s"], .25)
        self.assertEqual(selected["timing"]["postik_shared_request_s"], 2.75)
        slots = plan.slots_for_selection(current, selected, 3)
        self.assertEqual(len(slots), 6)
        self.assertEqual(len({r["id"] for r in slots}), 6)
        for row in slots:
            expected = current["plan"]["neural"]["admitted"][0 if row["method"] == "current" else 1]
            self.assertEqual(plan.physical_request(row["request"]), plan.physical_request(expected))
            self.assertEqual(row["source_method"], "current")
            self.assertEqual(plan.request_mode(row["request"]), "direct_first")

    def test_ties_preserve_current_even_when_not_first_admitted(self):
        current = fixture(current_index=1)
        selected, ranker = self.select(current, {"p0-c0": .5, "p0-c1": .5})
        self.assertEqual(ranker.calls, ["p0-c1", "p0-c0"])
        self.assertEqual(selected["selected_source_candidate_id"], "p0-c1")
        self.assertFalse(selected["changed_choice"])

    def test_single_candidate_cannot_change_current(self):
        selected, _ = self.select(fixture(1))
        self.assertEqual(selected["candidate_count"], 1)
        self.assertTrue(selected["preserved_current"])

    def test_empty_pool_keeps_two_counted_no_release_slots(self):
        current = fixture(0)
        selected, ranker = self.select(current)
        self.assertEqual(ranker.calls, [])
        slots = plan.slots_for_selection(current, selected)
        self.assertEqual(len(slots), 2)
        self.assertTrue(all(row["request"] is None for row in slots))

    def test_predicted_robot_contact_is_not_a_rejection(self):
        selected, _ = self.select(fixture())
        self.assertEqual(selected["candidate_count"], 2)
        self.assertEqual(selected["selected_source_candidate_id"], "p0-c1")

    def test_worker_error_or_absent_current_candidate_is_rejected(self):
        current = fixture(); current["status"] = "error"
        with self.assertRaises(ValueError): self.select(current)
        current = fixture(); current["choice"]["request"]["arm_gripper_angle"] = 2.
        with self.assertRaises(ValueError): self.select(current)

    def test_missing_proof_wrong_target_duplicate_id_or_declined_admitted_pool_rejected(self):
        for mutate in (
            lambda c: c["plan"]["neural"]["admitted"][1].pop("prepared_connection_sha256"),
            lambda c: c["plan"]["neural"]["admitted"][1].update(bucket_xy_m=[.8, .2]),
            lambda c: c["plan"]["neural"]["admitted"][1].update(id="p0-c0"),
            lambda c: c["choice"].update(request=None),
        ):
            current = fixture(); mutate(current)
            with self.assertRaises(ValueError): self.select(current)

    def test_bad_probability_or_forecast_does_not_silently_fallback(self):
        for value in (float("nan"), float("inf"), -1., 1.1, True):
            with self.assertRaises(ValueError): self.select(fixture(), {"p0-c0": value, "p0-c1": .5})
        with patch.object(Ranker, "predict", return_value={"score_m": .1}):
            with self.assertRaises(ValueError): self.select(fixture())

    def test_model_failure_is_not_disguised_as_preservation(self):
        with patch("sircus.mjlab.postik_ranker_model.predict", side_effect=ValueError("bad model")):
            with self.assertRaises(ValueError):
                plan.rerank_current(fixture(), {}, Ranker())

    def test_mutated_source_or_selection_fails_before_native_slots(self):
        current = fixture(); selected, _ = self.select(current)
        changed = deepcopy(current); changed["plan"]["neural"]["admitted"][0]["values"][4] += .01
        with self.assertRaises(ValueError): plan.slots_for_selection(changed, selected)
        for mutate in (
            lambda s: s.update(selected_source_candidate_id="p0-c0"),
            lambda s: s["choices"]["postik"]["request"].update(arm_gripper_angle=9.),
            lambda s: s["candidates"][1]["prediction"].update(score_m=999.),
            lambda s: s["candidates"].reverse(),
        ):
            damaged = deepcopy(selected); mutate(damaged)
            with self.assertRaises(ValueError): plan.slots_for_selection(current, damaged)

    def test_proof_root_checks_bytes(self):
        current = fixture(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for request in (current["choice"]["request"], *current["plan"]["neural"]["admitted"]):
                for prefix in ("context_resolution", "prepared_connection"):
                    p = root/request[prefix+"_file"]; p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"proof")
                    request[prefix+"_sha256"] = hashlib.sha256(b"proof").hexdigest()
            self.select(current, proof_root=root)
            (root/current["choice"]["request"]["prepared_connection_file"]).write_bytes(b"changed")
            with self.assertRaises(ValueError): self.select(current, proof_root=root)

    def test_native_repetitions_must_be_positive_integral(self):
        current = fixture(); selected, _ = self.select(current)
        for repeats in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): plan.slots_for_selection(current, selected, repeats)


if __name__ == "__main__": unittest.main()
