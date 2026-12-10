"""CPU-only contract, sampling and single-attempt bookkeeping tests."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import driven_fresh50_study as study
from sircus.mjlab.benchmark_verify import digest, sha


def fixture_slots():
    slots=[]
    for i in range(1,51):
        slots.append(dict(id=f"fresh-{i:02d}",case=f"fresh-{i:02d}",cohort="fresh",
            bucket_xy_m=[i*.01,.2],admitted=False,manifest=None,planning_s=float(i),reason="no_checked_setup"))
    for i in range(1,11):
        xy=[i*.01,-.2]
        manifest=dict(scene_sha256=digest({}),request=dict(id="immutable-parent-"+str(i),bucket_xy_m=xy))
        slots.append(dict(id=f"preserve-{i:02d}",case=f"{i:02d}",cohort="preservation",
            bucket_xy_m=xy,admitted=True,manifest=manifest,planning_s=None,reason=None))
    return dict(scene={},shots=slots)


class Fresh50ContractTests(unittest.TestCase):
    def test_explicit_coordinate_exclusions_import_prior_closures(self):
        points=set()
        study.coordinates(dict(bucket_xy_m=[1,2],provenance=dict(excluded_coordinates_m=[[3,4],[5,6]],
            excluded_coordinates=[[7,8]],train_layouts=[[9,10]],usable_grid={"a":[11,12]}),
            values=[.3,.4],motion_trace=dict(frames=[dict(bucket_xy_m=[90,91])])),points)
        self.assertEqual(points,{(1.,2.),(3.,4.),(5.,6.),(7.,8.),(9.,10.),(11.,12.)})

    def test_inventory_skips_dense_media_but_binds_coordinate_files(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/"contract.json").write_text(json.dumps(dict(excluded_coordinates_m=[[1,2]])))
            (root/"rows.jsonl").write_text(json.dumps(dict(bucket_xy_m=[3,4]))+"\n")
            (root/"frames").mkdir();(root/"frames/contract.json").write_text('{"bucket_xy_m":[8,9]}')
            result=study.history_inventory([root,root])
            self.assertEqual(result["excluded_coordinates_m"],[[1.,2.],[3.,4.]])
            self.assertEqual(len(result["files_sha256"]),2)
            self.assertEqual(result["files_sha256"][str((root/"contract.json").resolve())],sha(root/"contract.json"))

    def test_identical_archived_libraries_parsed_once_but_every_path_is_bound(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            raw=json.dumps(dict(original=[dict(bucket_xy_m=[.5,.6])],additions=[dict(bucket_xy_m=[.7,.8])]))
            for label in ("archive-a","archive-b"):
                folder=root/label;folder.mkdir();(folder/"shot-library-rows.json").write_text(raw)
            result=study.history_inventory([root])
            self.assertEqual(result["unique_payloads_parsed"],1)
            self.assertEqual(len(result["duplicate_files"]),1)
            self.assertEqual(len(result["files_sha256"]),2)
            self.assertEqual(result["excluded_coordinates_m"],[[.5,.6],[.7,.8]])
            self.assertEqual(result["metadata_bytes"],2*len(raw.encode()))

    def test_bare_legacy_layout_coordinates_are_not_lost_to_dedup(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);raw="[[0.2,0.3],[0.4,0.5]]"
            (root/"contract.json").write_text(raw);(root/"layouts.json").write_text(raw)
            result=study.history_inventory([root])
            self.assertEqual(result["excluded_coordinates_m"],[[.2,.3],[.4,.5]])
            self.assertEqual(result["unique_payloads_parsed"],2)

    def test_singular_interactive_request_coordinates_are_inventoried(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);folder=root/"evidence/interactive-random-id";folder.mkdir(parents=True)
            (folder/"request.json").write_text('{"bucket_xy_m":[1.1,0.12]}')
            (folder/"preview.json").write_text('{"bucket_xy_m":[1.2,0.13]}')
            (root/"positions.json").write_text('[{"bucket_xy_m":[1.3,0.14]}]')
            (root/"collection-plans.json").write_text('[{"bucket_xy_m":[1.4,0.15]}]')
            result=study.history_inventory([root])
            self.assertEqual(result["excluded_coordinates_m"],[[1.1,.12],[1.2,.13],[1.3,.14],[1.4,.15]])
            self.assertEqual(len(result["files_sha256"]),4)

    def test_inventory_fails_closed_on_oversize_placement_contract(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/"contract.json").write_text('{"bucket_xy_m":[1,2]}')
            with self.assertRaisesRegex(ValueError,"size budget"):
                study.history_inventory([root],max_json_bytes=4)

    def test_inventory_hard_budget_is_not_partial_success(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);(root/"contract.json").write_text('{"bucket_xy_m":[1,2]}')
            with self.assertRaisesRegex(ValueError,"resource budget"):
                study.history_inventory([root],max_files=0)

    def test_fifty_stratified_positions_reproducible_and_geometry_only(self):
        geometry=dict(fixed_arm_bounds={"Arm10":dict(center_xy_m=[0,0],radius_m=.08),
            "Arm14":dict(center_xy_m=[1.33731,0],radius_m=.08)},bucket_radius_m=.08,
            tabletop_xy_bounds_m=[[-.25,-.9],[1.7,.9]])
        inventory=dict(excluded_coordinates_m=[[.2,.3],[.4,.5]])
        controls=[dict(bucket_xy_m=[.55,.05])]
        positions,excluded=study.positions_from_inventory(inventory,geometry,controls)
        second,_=study.positions_from_inventory(inventory,geometry,controls)
        self.assertEqual(positions,second);self.assertEqual(len(positions),50)
        self.assertEqual(sum(row["stratum"]=="near_fixed_base" for row in positions),2)
        xy=np.array([row["bucket_xy_m"] for row in positions])
        self.assertGreaterEqual(np.linalg.norm(xy[:,None]-np.array(excluded)[None],axis=2).min(),.005)
        self.assertEqual(len(set(map(tuple,xy))),50)
        self.assertTrue(all(row["fixed_base_clearance_lower_bound_m"]>=.005 for row in positions))
        other,_=study.positions_from_inventory(inventory,geometry,controls,seed=study.SEED+1)
        self.assertNotEqual(positions,other)

    def test_contract_retains_all_declines_and_immutable_request_ids(self):
        contract=fixture_slots()
        with patch.object(study,"validate_manifest"):
            self.assertEqual(len(study.validate_slots(contract)),60)
        self.assertEqual(contract["shots"][-1]["manifest"]["request"]["id"],"immutable-parent-10")
        contract["shots"].pop(0)
        with self.assertRaisesRegex(ValueError,"denominator"):
            study.validate_slots(contract)

    def test_rejects_missing_time_overlap_and_wrong_target(self):
        for mutation in (lambda c:c["shots"][0].update(planning_s=None),
                         lambda c:c["shots"][0].update(bucket_xy_m=c["shots"][-1]["bucket_xy_m"]),
                         lambda c:c["shots"][-1]["manifest"]["request"].update(bucket_xy_m=[0,0]),
                         lambda c:c["shots"][0].update(id="../escape")):
            contract=fixture_slots();mutation(contract)
            with patch.object(study,"validate_manifest"),self.assertRaises(ValueError):
                study.validate_slots(contract)

    def test_all_failed_outcomes_stay_in_denominator_and_are_disjoint(self):
        records=[]
        for i,slot in enumerate(fixture_slots()["shots"]):
            row=copy.deepcopy(slot)
            row["audit"]=dict(released=False,capture=False,invalid_physics=False)
            if i<3:
                row["admitted"]=True
                row["audit"].update(released=i>0,invalid_physics=i==2)
            if row["cohort"]=="preservation":row["audit"].update(released=True,capture=True)
            records.append(row)
        summary=study.summarize(records)
        fresh=summary["fresh"]
        self.assertEqual(fresh["positions"],50);self.assertEqual(fresh["captures"],0)
        self.assertEqual(fresh["setup_declined"],47);self.assertEqual(fresh["release_blocked"],1)
        self.assertEqual(fresh["flight_misses"],1);self.assertEqual(fresh["invalid_physics"],1)
        self.assertEqual(fresh["planning_s"]["p90"],45.)
        self.assertEqual(fresh["planning_s"]["mean"],25.5)
        self.assertEqual(summary["preservation"]["captures"],10)

    def test_no_overwrite_of_frozen_evidence(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/"study.json";study.immutable_json(path,{"value":1})
            with self.assertRaisesRegex(ValueError,"overwrite"):
                study.immutable_json(path,{"value":2})
            self.assertEqual(json.loads(path.read_text()),{"value":1})

    def test_signed_contract_detects_post_outcome_change(self):
        value=study.signed(dict(values=[1,2]));study.verify_fingerprint(value)
        value["values"][0]=5
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            study.verify_fingerprint(value)

    def test_partial_planning_marker_is_never_retried(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);folder=root/"preparation/fresh-01";folder.mkdir(parents=True)
            (folder/"started.json").write_text("{}")
            frozen=dict(planner_binding={"frozen":True},positions=[dict(id="fresh-01",bucket_xy_m=[.3,.4])],
                recovery_confirmation="recovery",last_confirmation="last")
            planner=MagicMock()
            with patch.object(study,"cpu_only"),patch.object(study,"study_at",return_value=frozen), \
                 patch.object(study,"verify_all_sources"),patch.object(study,"verify_placement_freeze"), \
                 patch.object(study,"planner_from_command",return_value=(planner,{"frozen":True})), \
                 patch("sircus.mjlab.interactive_motion_planner.prepare_motion_shot") as call:
                with self.assertRaisesRegex(ValueError,"no silent retry"):
                    study.prepare(root)
                call.assert_not_called();planner.close.assert_called_once()

    def test_source_freeze_detects_any_computational_change(self):
        with patch.object(study,"sources_now",return_value={"native.py":"a","selector.py":"b"}):
            study.verify_all_sources(dict(source_sha256={"native.py":"a","selector.py":"b"}))
            with self.assertRaisesRegex(ValueError,"Computational source"):
                study.verify_all_sources(dict(source_sha256={"native.py":"a","selector.py":"changed"}))

    def test_bounded_gpu_batches(self):
        self.assertEqual([len(x) for x in study.chunks(list(range(60)))],[32,28])
        for n in (0,33,True):
            with self.assertRaises(ValueError):study.chunks([1],n)


if __name__=="__main__":unittest.main()
