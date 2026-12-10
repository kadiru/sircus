"""CPU identity, preservation, repeat selection and publication controls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sircus.mjlab import driven_last_miss_study as study
from sircus.mjlab import driven_recovery_study as shared
from sircus.mjlab.benchmark_verify import digest, sha
from sircus.mjlab.driven_environment import PROTOCOL
from sircus.mjlab.tests.test_driven_recovery_study import manifest as simple_manifest


def manifest(case, corrected=False):
    result = simple_manifest()
    result["request"]["id"] = ("corrected-" if corrected else "original-") + case
    result["request"]["bucket_xy_m"] = [float(case)/10, -.1]
    result["fingerprint"] = digest({k: v for k, v in result.items() if k != "fingerprint"})
    return result


def fixture():
    parent = dict(scene={}, assets="assets", calibration={}, identity={}, home={}, prior={},
        shots=[dict(case=f"{i:02d}", manifest=manifest(f"{i:02d}")) for i in range(1, 11)])
    preserved = {f"{i:02d}": manifest(f"{i:02d}", i in (4, 6)) for i in range(1, 10)}
    contract = {key: copy.deepcopy(parent[key]) for key in ("scene", "assets", "calibration", "identity", "home", "prior")}
    contract.update(version="sircus-driven-recovery-contract-v1", stage="search", cases=["10"],
        preservation_cases=list(study.PRESERVED), physics_substeps=64, motion_protocol=PROTOCOL,
        parent_bindings=dict(motion_protocol=PROTOCOL), recovery_bindings={},
        preserved_successes=[dict(case=case, manifest=m) for case, m in preserved.items()], shots=[])
    def slot(identifier, case, kind, m):
        return dict(id=identifier, case=case, kind=kind, repeat=0, admitted=True, reason=None,
            manifest=copy.deepcopy(m), bucket_xy_m=m["request"]["bucket_xy_m"], parameters={}, source_parent_id="source-"+case)
    contract["shots"].append(slot("last-search-a", "10", "candidate", manifest("10", True)))
    contract["shots"].append(slot("last-original-10", "10", "parent-control", manifest("10")))
    contract["shots"].extend(slot("last-preserve-"+case, case, "preserved-control", m) for case,m in preserved.items())
    contract["fingerprint"] = digest(contract)
    return parent, preserved, contract


def records(contract, capture=True):
    return [dict(slot, row=dict(route_quality=2, closest_opening_distance_m=.01),
        audit=dict(passed=True, released=True, capture=capture and slot["kind"] != "original", invalid_physics=False))
        for slot in shared.slots(contract)]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class LastMissScopeTests(unittest.TestCase):
    def test_exact_nine_successes_and_original10_required(self):
        parent, preserved, contract = fixture()
        self.assertEqual(len(study.validate_scope(contract, parent, preserved)), 11)
        for index in (1, 2, 5):
            altered = copy.deepcopy(contract)
            altered["shots"][index]["manifest"] = manifest(altered["shots"][index]["case"], True)
            if index == 5:  # corrected04 must not fall back to its failed original
                altered["shots"][index]["manifest"] = manifest("04")
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "recipe changed|control changed"):
                study.validate_scope(altered, parent, preserved)

    def test_other_targets_or_missing_preservation_rejected(self):
        parent, preserved, contract = fixture()
        contract["shots"][0]["case"] = "06"
        with self.assertRaisesRegex(ValueError, "Only the original case10"):
            study.validate_scope(contract, parent, preserved)
        parent, preserved, contract = fixture()
        contract["shots"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            study.validate_scope(contract, parent, preserved)

    def test_all_declines_and_misses_remain_case10_denominator(self):
        _, _, contract = fixture()
        rows = records(contract, False)
        rows[0].update(admitted=False)
        rows[0]["audit"]["released"] = False
        summary = shared.summarize(rows, cases=study.CASES)
        self.assertEqual([row["case"] for row in summary["by_case"]], ["10"])
        self.assertEqual(summary["by_case"][0]["requests"], 2)
        self.assertEqual(summary["by_case"][0]["setup_declined"], 1)
        self.assertEqual(summary["overall"]["requests"], 11)


class LastMissConfirmationTests(unittest.TestCase):
    def freeze(self, root, captured=True):
        _, _, contract = fixture()
        report = dict(records=records(contract, captured))
        search = root/"search"
        for name,value in (("contract.json",contract),("report.json",report),("audit.json",{})):
            write(search/name,value)
        with patch.object(study,"audited_report",return_value=(contract,report,{})):
            confirmation = study.freeze_confirmation(search,root/"confirmation")
        return search,contract,report,confirmation

    def test_winner_gets_three_exact_repeats_plus_twelve_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            search,contract,report,frozen=self.freeze(Path(directory))
            self.assertEqual(len(frozen["shots"]),15)
            group=[r for r in shared.slots(frozen) if r["kind"]=="confirmation"]
            self.assertEqual([r["repeat"] for r in group],[1,2,3])
            self.assertTrue(all(r["manifest"]==contract["shots"][0]["manifest"] for r in group))
            self.assertEqual({r["manifest"]["request"]["id"] for r in group},{"corrected-10"})
            self.assertTrue(study.verify_confirmation_association(search,contract,report,frozen))
            for mutation in ("winner","control","repeat","search_hash"):
                changed=copy.deepcopy(frozen)
                if mutation=="winner": changed["selected_winners"]["10"]="other"
                elif mutation=="control": changed["shots"][-1]["manifest"]=manifest("09",True)
                elif mutation=="repeat": changed["shots"][0]["repeat"]=2
                else: changed["confirmation_from"]["report_sha256"]="0"*64
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                    study.verify_confirmation_association(search,contract,report,changed)

    def test_no_capture_does_not_invent_a_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            search,contract,report,frozen=self.freeze(Path(directory),False)
            self.assertEqual(len(frozen["shots"]),12)
            self.assertEqual(frozen["selected_winners"],{})
            self.assertTrue(study.verify_confirmation_association(search,contract,report,frozen))

    def test_winner_uses_quality_distance_then_id_only_at_case10(self):
        _,_,contract=fixture(); row=records(contract)[0]
        proposals=[]
        for identifier,quality,distance,case in (("a",1,0.,"10"),("b",2,.02,"10"),("c",2,.01,"10"),("d",2,0.,"04")):
            proposals.append(dict(row,id=identifier,case=case,row=dict(route_quality=quality,closest_opening_distance_m=distance)))
        self.assertEqual(study.select_winners(proposals)["10"]["id"],"c")

    def test_ordered_history_rejects_nonadjacent_reused_ids_and_old_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); studies=[]
            for index in range(3):
                folder=root/str(index); _,_,contract=fixture()
                for row in contract["shots"]:row["id"]=f"pass{index}-"+row["id"]
                if studies:
                    previous=studies[-1][0]
                    contract["prior_search"]=dict(directory=str(previous),
                        contract_sha256=sha(previous/"contract.json"),report_sha256=sha(previous/"report.json"),audit_sha256=sha(previous/"audit.json"))
                report=dict(version=study.VERSION,records=records(contract))
                for name,value in (("contract.json",contract),("report.json",report),("audit.json",{})):write(folder/name,value)
                studies.append((folder,contract,report))
            self.assertTrue(study.verify_search_chain(studies))
            with patch.object(study,"audited_report",return_value=(studies[-1][1],studies[-1][2],{})):
                confirmed=study.freeze_confirmation(studies[-1][0],root/"confirmation")
            self.assertTrue(study.verify_search_chain(studies,(root/"confirmation",confirmed,{})))
            changed=copy.deepcopy(confirmed)
            changed["confirmation_from"]["report_sha256"]=sha(studies[0][0]/"report.json")
            with self.assertRaisesRegex(ValueError,"different audited case10"):
                study.verify_search_chain(studies,(root/"confirmation",changed,{}))
            changed=copy.deepcopy(studies)
            changed[-1][1]["shots"][0]["id"]=changed[0][1]["shots"][0]["id"]
            with self.assertRaisesRegex(ValueError,"globally distinct"):
                study.verify_search_chain(changed)


class LastMissEvidenceTests(unittest.TestCase):
    def test_resigned_menu_cannot_add_unplanned_settings_or_lose_declines(self):
        from sircus.mjlab.driven_last_miss_prepare import proposal_menu, RULE
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); _,_,contract=fixture()
            proposals=proposal_menu(manifest("10"))
            contract["rule"]=RULE
            contract["shots"]=contract["shots"][1:]
            logs=[]
            for proposal in proposals:
                logs.append(dict(proposal_id=proposal["id"],proposal_sha256=digest(proposal),
                    admitted=0,reason="finite_ik_unresolved",admitted_request_ids=[]))
                contract["shots"].append(dict(id=proposal["id"],case="10",kind="candidate",repeat=0,
                    admitted=False,manifest=None,bucket_xy_m=proposal["bucket_xy_m"],parameters={},
                    proposal_id=proposal["id"],proposal_sha256=digest(proposal),reason="finite_ik_unresolved"))
            menu=dict(rule=RULE,cases={"10":proposals})
            write(root/"proposals.json",menu)
            write(root/"preparation.json",dict(cases=[dict(case="10",records=logs)]))
            contract["proposal_sha256"]=sha(root/"proposals.json")
            contract["preparation_sha256"]=sha(root/"preparation.json")
            self.assertTrue(study.verify_preparation(root,contract))
            changed=copy.deepcopy(menu);changed["cases"]["10"][0]["values"][4]+=.001
            write(root/"proposals.json",changed);contract["proposal_sha256"]=sha(root/"proposals.json")
            with self.assertRaisesRegex(ValueError,"predeclared case10 menu"):
                study.verify_preparation(root,contract)
            write(root/"proposals.json",menu);contract["proposal_sha256"]=sha(root/"proposals.json")
            contract["shots"].pop()
            with self.assertRaisesRegex(ValueError,"exactly one candidate"):
                study.verify_preparation(root,contract)

    def test_prior_recovery_requires_three_unchanged_captures(self):
        parent,preserved,contract=fixture()
        bindings={key:{} for key in ("contract_sha256","report_sha256","audit_sha256","native_identity","common_physics_source_sha256")}
        bindings["motion_protocol"]=PROTOCOL
        old={key:copy.deepcopy(parent[key]) for key in ("scene","assets","calibration","identity","home","prior")}
        old.update(parent_bindings=bindings,motion_protocol=PROTOCOL)
        rows=[]
        for case,m in preserved.items():
            for repeat in ((1,2,3) if case in ("04","06") else (0,)):
                rows.append(dict(case=case,kind="confirmation" if repeat else "preservation",repeat=repeat,
                    manifest=m,audit=dict(capture=True,released=True,invalid_physics=False)))
        recovery=dict(search=dict(directory="search"),confirmation=dict(directory="confirmation"))
        def load(binding): return (old,{"records":rows}, {})
        with patch.object(study,"_bound_recovery",side_effect=load),patch.object(shared,"verify_confirmation_association"):
            self.assertEqual(study.preserved_sources(parent,bindings,recovery),preserved)
            rows[3]["audit"]["capture"]=False
            with self.assertRaisesRegex(ValueError,"three exact audited captures"):
                study.preserved_sources(parent,bindings,recovery)

    def test_changed_prior_artifact_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ("contract.json","report.json","audit.json"): write(root/name,{})
            binding=dict(directory=directory,contract_sha256="0"*64,report_sha256=sha(root/"report.json"),audit_sha256=sha(root/"audit.json"))
            with self.assertRaisesRegex(ValueError,"artifact changed"):
                study._bound_recovery(binding)


class LastMissPublicationTests(unittest.TestCase):
    def test_followup_keeps_earlier_rows_replays_and_binds_prior_search(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); earlier=root/"initial"; current=root/"clearance"; latest=root/"third"
            data={}
            previous=None
            for folder,prefix in ((earlier,"initial-"),(current,"clearance-"),(latest,"third-")):
                _,_,contract=fixture()
                for item in contract["shots"]: item["id"]=prefix+item["id"]
                contract["menu_name"]="initial" if folder==earlier else "clearance"
                slot=shared.slots(contract)[0]
                frame=dict(time=0.,link_positions10=[[0.,0.,0.]]*7,link_positions14=[[0.,0.,0.]]*7)
                row=dict(native_cache_file="driven-flight.npz",native_cache_sha256="b"*64,motion_cache_sha256="c"*64,
                    motion_trace=dict(released=True,release_time=.25,frames=[frame,dict(frame,time=.25),dict(frame,time=4.25)]),
                    settle_gate={},approach_duration_s=0.,settling_duration_s=.25)
                report=dict(version=study.VERSION,records=[dict(slot,row=row,world_index=0,batch="batches/000",
                    audit=dict(released=True,capture=False,route="not_captured",invalid_physics=False,max_retention_s=0.))])
                receipt=dict(checks_count=10)
                if previous is not None:
                    contract["prior_search"]=dict(directory=str(previous),contract_sha256=sha(previous/"contract.json"),
                        report_sha256=sha(previous/"report.json"),audit_sha256=sha(previous/"audit.json"))
                for name,value in (("contract.json",contract),("report.json",report),("audit.json",receipt)):write(folder/name,value)
                (folder/"batches/000").mkdir(parents=True)
                np.savez(folder/"batches/000/driven-flight.npz",time_s=np.arange(257)/15360,position_m=np.zeros((257,1,3)))
                data[folder]=(contract,report,receipt)
                previous=folder
            def load(path):return data[Path(path)]
            with patch.object(study,"audited_report",side_effect=load),patch.object(shared,"audited_report",side_effect=load):
                first=study.publish(earlier,root/"public/result.json")
                saved=root/"public/last-miss-replays/initial-last-search-a.json"
                previous=saved.read_bytes()
                combined=study.publish(current,root/"public/result.json",earlier_search=earlier)
                self.assertEqual([r["id"] for r in combined["results"]],["initial-last-search-a","clearance-last-search-a"])
                self.assertEqual(len(combined["provenance"]["studies"]),2)
                self.assertEqual(combined["checks_count"],20)
                self.assertEqual(saved.read_bytes(),previous)
                self.assertEqual(combined["results"][0]["replay_sha256"],first["results"][0]["replay_sha256"])
                index=json.loads((root/"public/last-miss-replays/manifest.json").read_text())
                self.assertEqual(len(index["replays"]),2)
                all_passes=study.publish(latest,root/"public/result.json",earlier_search=[earlier,current])
                self.assertEqual([r["id"] for r in all_passes["results"]],
                    ["initial-last-search-a","clearance-last-search-a","third-last-search-a"])
                self.assertEqual(all_passes["checks_count"],30)
                self.assertEqual(len(all_passes["provenance"]["studies"]),3)
                self.assertEqual(saved.read_bytes(),previous)
                for missing_or_unordered in ([current],[current,earlier],[earlier]):
                    with self.subTest(paths=missing_or_unordered),self.assertRaises(ValueError):
                        study.publish(latest,root/"public/result.json",earlier_search=missing_or_unordered)
                with self.assertRaisesRegex(ValueError,"Supply the bound earlier"):
                    study.publish(current,root/"public/result.json")
                data[current][0]["prior_search"]["report_sha256"]="0"*64
                with self.assertRaisesRegex(ValueError,"artifact changed"):
                    study.publish(current,root/"public/result.json",earlier_search=earlier)

    def test_separate_lazy_payload_keeps_the_old_publisher_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); _,_,contract=fixture();slot=shared.slots(contract)[0]
            frame=dict(time=0.,link_positions10=[[0.,0.,0.]]*7,link_positions14=[[0.,0.,0.]]*7)
            movie=dict(released=True,release_time=.25,frames=[frame,dict(frame,time=.25),dict(frame,time=4.25)])
            row=dict(native_cache_file="driven-flight.npz",native_cache_sha256="b"*64,motion_cache_sha256="c"*64,
                motion_trace=movie,settle_gate={},approach_duration_s=0.,settling_duration_s=.25)
            record=dict(slot,row=row,world_index=0,batch="batches/000",audit=dict(released=True,capture=True,route="direct",invalid_physics=False,max_retention_s=1.))
            report=dict(records=[record]); receipt=dict(checks_count=10)
            for name,value in (("contract.json",contract),("report.json",report),("audit.json",receipt)):write(root/name,value)
            (root/"batches/000").mkdir(parents=True)
            np.savez(root/"batches/000/driven-flight.npz",time_s=np.arange(257)/15360,position_m=np.zeros((257,1,3)))
            with patch.object(study,"audited_report",return_value=(contract,report,receipt)),patch.object(shared,"audited_report",return_value=(contract,report,receipt)):
                published=study.publish(root,root/"public/last.json")
                old=shared.publish(root,root/"old/public.json")
            self.assertEqual(published["version"],study.DISPLAY_VERSION)
            self.assertEqual(published["target_cases"],["10"])
            self.assertEqual(published["preservation_cases"],list(study.PRESERVED))
            self.assertEqual(published["summary"]["by_case"][0]["case"],"10")
            item=published["results"][0]
            self.assertEqual(item["replay_url"],"/api/driven-last-miss-replays/last-search-a")
            self.assertEqual(item["replay_sha256"],sha(root/"public/last-miss-replays/last-search-a.json"))
            self.assertEqual(old["version"],shared.DISPLAY_VERSION)
            self.assertEqual([r["case"] for r in old["summary"]["by_case"]],["04","06"])
            self.assertEqual(old["results"][0]["replay_url"],"/api/driven-recovery-replays/last-search-a")


if __name__=="__main__":unittest.main()
