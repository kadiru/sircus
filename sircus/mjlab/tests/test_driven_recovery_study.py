"""CPU-only accounting, identity and publication tests for driven recovery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import driven_recovery_study as study
from sircus.mjlab.benchmark_verify import digest, sha
from sircus.mjlab.driven_environment import PROTOCOL


def manifest():
    points = [[0.] * 12, [0.] * 6 + [1.] * 6, [2.] * 6 + [1.] * 6]
    board = np.eye(4); board[:3, 3] = [.6, 0., .5]
    dropper = np.eye(4); dropper[:3, 3] = [.6, 0., .93]
    value = dict(version="sircus-driven-checked-path-v1", waypoints_rad=points,
        home_q_rad=points[0], endpoint_q_rad=points[-1], proof_closure={},
        proof_closure_sha256=digest({}), scene_sha256=digest({}), request_sha256="a"*64,
        request=dict(id="unchanged-request", selected_q10=points[-1][:6], selected_q14=points[-1][6:],
            bucket_xy_m=[1., -.1], values=[.6, 0., .5, 25., .3],
            board_heading_offset_deg=0., board_twist_deg=0.),
        targets=dict(board_world=board.tolist(), dropper_flange_world=dropper.tolist(), release_center_m=[.6, 0., .835]))
    value["fingerprint"] = digest(value)
    return value


def contract():
    shared = manifest()
    value = dict(version="sircus-driven-recovery-contract-v1", stage="search", scene={}, physics_substeps=64,
        motion_protocol=PROTOCOL, parent_bindings=dict(common_physics_source_sha256={"physics.py": "x"}),
        shots=[dict(id="search-04-a", case="04", kind="candidate", repeat=0, admitted=True,
                    manifest=shared, bucket_xy_m=[1., -.1], source_parent_id="parent-04", parameters={})])
    value["fingerprint"] = digest(value)
    return value


def outcome(kind, *, admitted=True, released=True, captured=False, case="04", parent="search-04-a"):
    return dict(kind=kind, case=case, parent_id=parent, admitted=admitted,
                audit=dict(released=released, capture=captured, invalid_physics=False))


class RecoveryIdentityTests(unittest.TestCase):
    def test_repeat_slots_keep_authenticated_request_id(self):
        value = contract()
        second = copy.deepcopy(value["shots"][0])
        second.update(id="search-04-b", repeat=1)
        value["shots"].append(second)
        rows = study.validate_slots(value)
        self.assertEqual(rows[0]["kind"], "search")
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        self.assertEqual(rows[0]["manifest"], rows[1]["manifest"])

    def test_duplicate_or_path_like_slot_ids_rejected(self):
        for identifier in ("../escape", "-leading", "MixedCase", "a"*81):
            value = contract(); value["shots"][0]["id"] = identifier
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                study.validate_slots(value)
        value = contract(); value["shots"].append(copy.deepcopy(value["shots"][0]))
        with self.assertRaises(ValueError): study.validate_slots(value)

    def test_admission_and_target_mismatch_rejected(self):
        value = contract(); value["shots"][0]["manifest"] = None
        with self.assertRaises(ValueError): study.validate_slots(value)
        value = contract(); value["shots"][0]["bucket_xy_m"] = [0., 0.]
        with self.assertRaises(ValueError): study.validate_slots(value)

    def test_frozen_contract_and_parent_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"contract.json"
            value = contract(); path.write_text(json.dumps(value))
            self.assertEqual(study.contract_at(Path(directory))["fingerprint"], value["fingerprint"])
            value["stage"] = "confirmation"; path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): study.contract_at(Path(directory))
        study.verify_sources(contract(), {"physics.py": "x", "new-runner.py": "y"})
        with self.assertRaises(ValueError): study.verify_sources(contract(), {"physics.py": "changed"})

    def test_bounded_chunking(self):
        self.assertEqual([len(part) for part in study.chunks(list(range(70)))], [32, 32, 6])
        for invalid in (0, 33, 2.5, True):
            with self.assertRaises(ValueError): study.chunks([1], invalid)


class RecoveryAccountingTests(unittest.TestCase):
    def test_declines_blocks_and_flight_misses_all_remain_in_denominator(self):
        rows = [outcome("search", admitted=False, released=False),
                outcome("search", released=False), outcome("search"), outcome("search", captured=True),
                outcome("preservation", captured=True, case="01")]
        totals = study.summarize(rows)
        self.assertEqual(totals["overall"]["requests"], 5)
        self.assertEqual(totals["by_kind"]["search"]["captures"], 1)
        self.assertEqual(totals["by_kind"]["search"]["setup_declined"], 1)
        self.assertEqual(totals["by_kind"]["search"]["release_blocked"], 1)
        self.assertEqual(totals["by_case"][1]["requests"], 0)

    def test_three_repeats_are_per_recipe_not_pooled(self):
        rows = [outcome("confirmation", captured=True) for _ in range(3)]
        rows += [outcome("confirmation", captured=i<2, parent="search-04-b") for i in range(3)]
        groups = study.summarize(rows)["confirmation_groups"]
        self.assertEqual([row["three_of_three"] for row in groups], [True, False])
        self.assertEqual([row["captures"] for row in groups], [3, 2])

    def test_winner_rule_excludes_invalid_and_is_deterministic(self):
        rows = []
        for identifier, quality, distance, invalid in (("a",1,.001,False),("b",2,.02,False),
                                                      ("c",2,.01,False),("d",2,0.,True)):
            record=outcome("search",captured=True)
            record.update(id=identifier,row=dict(route_quality=quality,closest_opening_distance_m=distance))
            record["audit"]["invalid_physics"]=invalid
            rows.append(record)
        self.assertEqual(study.select_winners(rows)["04"]["id"],"c")

    def test_confirmation_freezes_twenty_worlds_without_renaming_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); search=root/"search"; search.mkdir(); parent=root/"parent"; parent.mkdir()
            frozen=contract(); frozen["shots"]=[]
            for case in ("04","06"):
                for kind in ("candidate","parent-control"):
                    slot=copy.deepcopy(contract()["shots"][0])
                    slot.update(id=f"{kind}-{case}",case=case,kind=kind)
                    frozen["shots"].append(slot)
            for case in ("01","02","03","05","07","08","09"):
                slot=copy.deepcopy(contract()["shots"][0]);slot.update(id="preserve-"+case,case=case,kind="preserved-control")
                frozen["shots"].append(slot)
            (parent/"contract.json").write_text(json.dumps(dict(shots=[dict(case="10",manifest=manifest())])))
            frozen["parent_bindings"].update(directory=str(parent),contract_sha256=sha(parent/"contract.json"))
            records=[]
            for slot in study.slots(frozen):
                records.append(dict(slot,audit=dict(capture=slot["kind"]=="search",released=True,invalid_physics=False),
                                    row=dict(route_quality=2,closest_opening_distance_m=.01)))
            report=dict(records=records)
            for name,obj in (("contract.json",frozen),("report.json",report),("audit.json",{})):
                (search/name).write_text(json.dumps(obj))
            with patch.object(study,"audited_report",return_value=(frozen,report,{})):
                result=study.freeze_confirmation(search,root/"confirmation")
            self.assertEqual(len(result["shots"]),20)
            normalized=study.slots(result)
            self.assertEqual(sum(row["kind"]=="confirmation" for row in normalized),6)
            self.assertEqual(sum(row["kind"]=="preservation" for row in normalized),7)
            self.assertEqual(sum(row["kind"]=="original" for row in normalized),7)
            self.assertEqual({row["manifest"]["request"]["id"] for row in normalized},{"unchanged-request"})
            self.assertEqual(len({row["id"] for row in normalized}),20)
            self.assertTrue(study.verify_confirmation_association(search,frozen,report,result))
            wrong=copy.deepcopy(result);wrong["confirmation_from"]["report_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"different audited search"):
                study.verify_confirmation_association(search,frozen,report,wrong)
            wrong=copy.deepcopy(result);wrong["selected_winners"]["04"]="different-winner"
            with self.assertRaisesRegex(ValueError,"winner rule"):
                study.verify_confirmation_association(search,frozen,report,wrong)
            wrong=copy.deepcopy(result)
            changed=next(slot for slot in wrong["shots"] if slot["kind"]=="confirmation")
            changed["manifest"]["request"]["id"]="substituted-request"
            with self.assertRaisesRegex(ValueError,"exact selected screening recipe"):
                study.verify_confirmation_association(search,frozen,report,wrong)


class RecoveryPublicationTests(unittest.TestCase):
    def test_lazy_replay_status_hash_and_immutable_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); (root/"batches/000").mkdir(parents=True)
            frozen=contract(); slot=study.slots(frozen)[0]
            frame=dict(time=0., link_positions10=[[0.,0.,0.]]*7, link_positions14=[[0.,0.,0.]]*7)
            movie=dict(released=True, release_time=.25, frames=[frame,dict(frame,time=.25),dict(frame,time=4.25)])
            row=dict(native_cache_file="driven-flight.npz", native_cache_sha256="b"*64, motion_cache_sha256="c"*64,
                     motion_trace=movie, settle_gate={}, approach_duration_s=0., settling_duration_s=.25)
            record=dict(slot,row=row,world_index=0,batch="batches/000",
                        audit=dict(released=True,capture=True,route="direct",invalid_physics=False,max_retention_s=1.))
            report=dict(records=[record]); receipt=dict(checks_count=10)
            for name,obj in (("contract.json",frozen),("report.json",report),("audit.json",receipt)):
                (root/name).write_text(json.dumps(obj))
            np.savez(root/"batches/000/driven-flight.npz",time_s=np.arange(257)/15360,position_m=np.zeros((257,1,3)))
            with patch.object(study,"audited_report",return_value=(frozen,report,receipt)):
                payload=study.publish(root,root/"public/display.json")
                item=payload["results"][0]
                self.assertNotIn("motion_trace",item)
                self.assertEqual(item["kind"],"search")
                path=root/"public/recovery-replays/search-04-a.json"
                replay=json.loads(path.read_text())
                self.assertEqual(replay["status"],"completed")
                self.assertEqual(replay["provenance"]["substeps"],64)
                self.assertEqual(item["replay_sha256"],sha(path))
                path.write_text("{}");
                with self.assertRaisesRegex(ValueError,"replace a different"):
                    study.publish(root,root/"public/display.json")


if __name__ == "__main__": unittest.main()
