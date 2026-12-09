"""CPU multistart import accounting, deterministic ranking and proof binding."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import driven_last_miss_multistart as imported
from sircus.mjlab import driven_last_miss_study as study
from sircus.mjlab.benchmark_verify import digest, read, sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def probe_fixture(root, branches=2):
    original = dict(id="original10", bucket_xy_m=[1.1648010763056866, .1342459146511199],
        values=[.6, -.1, .45, 20., .2], selected_q10=[0.]*6, selected_q14=[1.]*6,
        board_heading_offset_deg=2., board_twist_deg=0.)
    context = dict(home={}, scene={}, prior=dict(records=[]), parent_bindings=dict(contract_sha256="a"*64),
        shots=[dict(case="10", kind="original", manifest=dict(request=original))])
    proposals, attempts, rows, manifests = [], [], [], {}
    for index in range(48):
        proposal = dict(id=f"multi10-setting-{index:02d}", bucket_xy_m=original["bucket_xy_m"],
            values=[.6 + .001*index, -.1, .45, 20., .2], board_heading_offset_deg=2., board_twist_deg=0.,
            seed_q10=original["selected_q10"], seed_q14=original["selected_q14"], seed_family="original",
            source_parent_id=original["id"], geometry_id="intentionally-shared-label")
        proposals.append(proposal)
        ids = []
        for branch in range(branches if index < 2 else 0):
            identifier = proposal["id"] + f"-b{branch}"
            ids.append(identifier)
            request = dict(proposal, id=identifier, proposal_id=proposal["id"], command_values=proposal["values"],
                selected_q10=proposal["seed_q10"], selected_q14=proposal["seed_q14"])
            request_file, manifest_file = "requests/"+identifier+".json", "manifests/"+identifier+".json"
            write(root/request_file, request)
            manifest = dict(request=request, request_sha256=sha(root/request_file), min_clearance_m=.005,
                targets=dict(release_center_m=[.6, -.1, .6875]), proof_closure={})
            write(root/manifest_file, manifest)
            manifests[identifier] = manifest
            rows.append(dict(id=identifier, request_file=request_file, manifest_file=manifest_file,
                values=proposal["values"], heading_deg=2., twist_deg=0., seed_family="original",
                path_min_clearance_m=.005, predicted_robot_min_m=.01,
                predicted_crossings=[dict(route="direct", xy_error_m=.01+.001*branch+.1*index)]))
        attempts.append(dict(proposal_id=proposal["id"], proposal_sha256=digest(proposal), admitted=len(ids),
            admitted_request_ids=ids, reason=None if ids else "no_checked_path", timing={}))
    write(root/"proposals.json", dict(proposals=proposals, scope="CPU only"))
    write(root/"preparation.json", dict(attempts=attempts, elapsed_s=1.))
    (root/"probe.py").write_text("# CPU-only frozen script\n")
    for name in ("endpoint-decisions.json", "path-decisions.json", "ik-pools.json"):
        write(root/name, [])
    write(root/"proofs"/"extra-unselected-proof.json", dict(proof="preserve me"))
    write(root/"report.json", dict(version=imported.PROBE_VERSION, attempts=48, admitted=len(rows), native_drops=0,
        source_parent_contract_sha256="a"*64, probe_script_sha256=sha(root/"probe.py"), results=rows))
    def extractor(request_path, proof_root, **kwargs):
        identifier=read(request_path)["id"]
        # The production extractor independently authenticates the complete path.
        return copy.deepcopy(manifests[identifier])
    return context, manifests, extractor


class RankingTests(unittest.TestCase):
    def test_clearance_class_then_best_route_error_then_clearance_and_id(self):
        rows = [dict(id="collision", predicted_robot_min_m=-.001, predicted_crossings=[dict(xy_error_m=0.)]),
            dict(id="direct", predicted_robot_min_m=.3, predicted_crossings=[dict(xy_error_m=.02)]),
            dict(id="table-b", predicted_robot_min_m=.02, predicted_crossings=[dict(xy_error_m=.7), dict(xy_error_m=.01)]),
            dict(id="table-a", predicted_robot_min_m=.02, predicted_crossings=[dict(xy_error_m=.01)]),
            dict(id="clearer", predicted_robot_min_m=.03, predicted_crossings=[dict(xy_error_m=.01)]),
            dict(id="unknown", predicted_robot_min_m=None, predicted_crossings=[])]
        self.assertEqual([r["id"] for r in sorted(rows, key=imported.rank)],
            ["clearer", "table-a", "table-b", "direct", "collision", "unknown"])

    def test_diversity_uses_exact_geometry_not_human_label_then_fills(self):
        with tempfile.TemporaryDirectory() as directory:
            context, _, extractor = probe_fixture(Path(directory))
            with patch.object(imported, "extract_checked_path", side_effect=extractor):
                data = imported.load_probe(directory, context)
            selected = imported.select_branches(data["report"]["results"], data["proposals"], data["requests"], 3)
            self.assertEqual(selected, ["multi10-setting-00-b0", "multi10-setting-01-b0", "multi10-setting-00-b1"])
            with self.assertRaises(ValueError):
                imported.select_branches([], {}, {}, 23)


class EvidenceTests(unittest.TestCase):
    def test_variable_proposal_count_is_explicit_and_not_native_drop_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); context,_,extractor=probe_fixture(root)
            for name,key in (("proposals.json","proposals"),("preparation.json","attempts")):
                value=read(root/name); value[key]=value[key][:27]; write(root/name,value)
            report=read(root/"report.json"); report["attempts"]=27; write(root/"report.json",report)
            with patch.object(imported,"extract_checked_path",side_effect=extractor):
                data=imported.load_probe(root,context)
            self.assertEqual(data["counts"]["cpu_proposals"],27)
            self.assertEqual(data["counts"]["cpu_declined_proposals"],25)
            self.assertEqual(data["counts"]["cpu_admitted_branches"],4)
            self.assertEqual(data["counts"]["cpu_native_drops"],0)

    def test_seed_source_reextracts_original_proof_and_preserves_entire_predecessor(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); context,_,extractor=probe_fixture(root)
            request_file="requests/multi10-setting-00-b0.json"
            manifest_file="manifests/multi10-setting-00-b0.json"
            binding=dict(directory=str(root),request_file=request_file,request_sha256=sha(root/request_file),
                manifest_file=manifest_file,manifest_sha256=sha(root/manifest_file),proof_root="proofs",
                q10_from_source=True,q14_from_source=True)
            proposal=read(root/"proposals.json")["proposals"][0]
            cache={}
            with patch.object(imported,"extract_checked_path",side_effect=extractor) as checker:
                imported.authenticate_seed(binding,proposal,context,cache)
                imported.authenticate_seed(binding,proposal,context,cache)
                self.assertEqual(checker.call_count,1)
                self.assertIn("proofs/extra-unselected-proof.json",cache[digest(binding)]["files_sha256"])
                changed=copy.deepcopy(proposal); changed["seed_q14"][0]+=.1
                with self.assertRaisesRegex(ValueError,"differs from its authenticated"):
                    imported.authenticate_seed(binding,changed,context,cache)
                changed=copy.deepcopy(binding); changed["request_sha256"]="b"*64
                with self.assertRaisesRegex(ValueError,"source bytes changed"):
                    imported.authenticate_seed(changed,proposal,context,{})

    def imported_fixture(self, root, prior_menu="clearance", prior_capture=False):
        probe, prior, output = root/"probe", root/"prior", root/"search-elbow"
        probe.mkdir()
        context, _, extractor=probe_fixture(probe)
        context.update(menu_name=prior_menu, stage="search")
        context["shots"][0].update(id="old-original-10", repeat=0, admitted=True, reason=None,
            bucket_xy_m=context["shots"][0]["manifest"]["request"]["bucket_xy_m"])
        for index in range(1,10):
            row=copy.deepcopy(context["shots"][0])
            row.update(id=f"old-preserve-{index:02d}", case=f"{index:02d}", kind="preservation")
            context["shots"].append(row)
        for name,value in (("contract.json",context),("report.json",dict(records=[])),("audit.json",{})):
            write(prior/name,value)
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=""), \
                patch.object(study,"audited_report",return_value=(context,
                    dict(records=[dict(kind="search",audit=dict(capture=True))] if prior_capture else []),{})), \
                patch("sircus.mjlab.corrected_grid.source_manifest",return_value={}), \
                patch("sircus.mjlab.driven_motion_study.audit_assets",return_value=dict(asset_sha256={})), \
                patch("sircus.mjlab.driven_recovery_study.verify_sources"), \
                patch.object(imported,"extract_checked_path",side_effect=extractor):
            contract=imported.freeze(probe,prior,output)
        return output,contract,extractor

    def test_failed_elbow_followup_gets_inventory_bound_controls_and_keeps_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output,contract,extractor=self.imported_fixture(Path(directory), prior_menu="elbow")
            source=read(Path(directory)/"prior/contract.json")
            prefix="elbow-"+read(output/"cpu-evidence.json")["inventory_sha256"][:12]
            controls=[s for s in contract["shots"] if s["kind"] != "candidate"]
            self.assertEqual(len(controls),10)
            for control, original in zip(controls,source["shots"],strict=True):
                self.assertEqual(control["manifest"],original["manifest"])
                self.assertEqual(control["id"],prefix+"-"+control["kind"]+"-"+control["case"])
            with patch.object(imported,"extract_checked_path",side_effect=extractor):
                self.assertTrue(imported.verify_preparation(output,contract))
                changed=copy.deepcopy(contract)
                changed["shots"][-1]["id"]="elbow-preservation-09"
                with self.assertRaisesRegex(ValueError,"Control trial IDs"):
                    imported.verify_preparation(output,changed)
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError,"audited unresolved"):
            self.imported_fixture(Path(directory), prior_menu="elbow", prior_capture=True)

    def test_freeze_preserves_exact_requests_and_ten_controls_without_ik(self):
        with tempfile.TemporaryDirectory() as directory:
            output,contract,extractor=self.imported_fixture(Path(directory))
            self.assertEqual(contract["maximum_native_releases"],14)
            self.assertEqual(contract["cpu_probe_counts"]["cpu_proposals"],48)
            self.assertEqual(contract["cpu_probe_counts"]["cpu_declined_proposals"],46)
            controls=[s for s in contract["shots"] if s["kind"] != "candidate"]
            self.assertEqual(len(controls),10)
            self.assertTrue(all(s["id"].startswith("elbow-") for s in controls))
            self.assertEqual(controls[0]["id"],"elbow-original-10")
            self.assertEqual(contract["shots"][0]["id"],contract["shots"][0]["manifest"]["request"]["id"])
            with patch.object(imported,"extract_checked_path",side_effect=extractor):
                self.assertTrue(imported.verify_preparation(output,contract))
                changed=copy.deepcopy(contract)
                changed["shots"][0]["parameters"]["board_tilt_deg"]+=1
                with self.assertRaisesRegex(ValueError,"branch or parameters changed"):
                    imported.verify_preparation(output,changed)
                changed=copy.deepcopy(contract)
                changed["shots"][0],changed["shots"][1]=changed["shots"][1],changed["shots"][0]
                with self.assertRaisesRegex(ValueError,"deterministic branch selection"):
                    imported.verify_preparation(output,changed)

    def test_all_branches_authenticated_and_declines_not_counted_as_native(self):
        with tempfile.TemporaryDirectory() as directory:
            context, _, extractor = probe_fixture(Path(directory))
            with patch.object(imported, "extract_checked_path", side_effect=extractor) as check:
                data = imported.load_probe(directory, context)
            self.assertEqual(check.call_count, 4)
            self.assertEqual(data["counts"], dict(cpu_proposals=48, cpu_admitted_proposals=2,
                cpu_declined_proposals=46, cpu_admitted_branches=4, cpu_native_drops=0))
            self.assertIn("proofs/extra-unselected-proof.json", data["files"])
            self.assertEqual(imported._selection(data)["selected_native_candidates"], 4)

    def test_missing_decline_foreign_target_or_modified_request_rejected(self):
        for mutation in ("missing_decline", "foreign_target", "request_value", "invented_branch", "lost_branch", "proof"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root=Path(directory); context, manifests, extractor=probe_fixture(root)
                if mutation == "missing_decline":
                    value=read(root/"preparation.json"); value["attempts"].pop(); write(root/"preparation.json",value)
                elif mutation == "foreign_target":
                    value=read(root/"proposals.json"); value["proposals"][0]["bucket_xy_m"]=[0.,0.]; write(root/"proposals.json",value)
                elif mutation == "request_value":
                    path=root/"requests/multi10-setting-00-b0.json"; value=read(path); value["values"][4]+=.1; write(path,value)
                elif mutation == "invented_branch":
                    write(root/"requests/multi10-extra-b0.json", {})
                elif mutation == "lost_branch":
                    value=read(root/"report.json"); value["results"].pop(); value["admitted"]-=1; write(root/"report.json",value)
                else:
                    path=root/"manifests/multi10-setting-00-b0.json"; value=read(path); value["min_clearance_m"]=-.01; write(path,value)
                with patch.object(imported,"extract_checked_path",side_effect=extractor), self.assertRaises(ValueError):
                    imported.load_probe(root,context)

    def test_complete_inventory_binds_unselected_proofs_and_script(self):
        for name in ("proofs/extra-unselected-proof.json", "probe.py", "endpoint-decisions.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root=Path(directory); context, _, extractor=probe_fixture(root)
                frozen=imported.inventory(root)
                (root/name).write_text("changed")
                with patch.object(imported,"extract_checked_path",side_effect=extractor), self.assertRaisesRegex(ValueError,"inventory changed"):
                    imported.load_probe(root,context,expected_files=frozen)

    def test_external_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); probe_fixture(root)
            (root/"escaped").symlink_to(root/"probe.py")
            with self.assertRaisesRegex(ValueError,"symlinks"):
                imported.inventory(root)

    def test_dispatch_only_elbow_leaves_old_menu_verifier_intact(self):
        with patch.object(imported,"verify_preparation",return_value=True) as verify:
            self.assertTrue(study.verify_preparation(Path("unused"),dict(menu_name="elbow")))
            verify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
