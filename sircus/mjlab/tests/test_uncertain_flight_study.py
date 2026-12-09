"""Matched correction preserves commands, all repeat identities and denominators."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    from sircus.mjlab import uncertain_flight_study as study
from sircus.mjlab.tests.test_postik_ranker_plan import fixture


def experiment():
    layouts,selections=[],[]
    for i,suffix in enumerate(("03","25","27","28","32","34","38","43")):
        identity="confirmed-seed-test-"+suffix
        site=json.loads(json.dumps(fixture(mode="direct_first" if i%2 else "reference")).replace("p0",identity))
        layout=dict(site["layout"],diagnostic_role="loss" if suffix in study.LOSSES else "gained_control")
        current=site["choice"]["request"]
        expanded=deepcopy(current);expanded["values"][4]+=.04;expanded["id"]+="-expanded"
        selected="current" if i%2==0 else "expanded"
        originals=dict(current=current,expanded=expanded)
        layouts.append(layout)
        selections.append(dict(id=identity,bucket_xy_m=layout["bucket_xy_m"],role=layout["diagnostic_role"],
            originals=originals,previous_selection=dict(selected="expanded" if suffix=="34" else "current",
                request=deepcopy(originals["expanded" if suffix=="34" else "current"])),selection=dict(selected=selected,request=deepcopy(originals[selected]),reason="fixture")))
    return layouts,selections,study.slots_for_selections(layouts,selections)


def observed(slots):
    rows=[]
    for s in slots:
        success=s["source_method"]=="current"
        rows.append(dict(id=s["id"],adapter_directory="native-"+s["source_method"],
            board_first_score=dict(route_success=success,invalid_physics=False,route_class="direct" if success else "miss")))
    return rows


@unittest.skipUnless(HAVE_TORCH, "Existing native study imports require PyTorch; covered in pinned Ubuntu environment")
class UncertainFlightStudyTests(unittest.TestCase):
    def test_exact_72_unique_repeats_preserve_every_physical_field(self):
        layouts,selections,slots=experiment()
        self.assertEqual(len(slots),72)
        self.assertEqual(len({s["id"] for s in slots}),72)
        self.assertTrue(all(s["id"].startswith("uncertain-flight-") for s in slots))
        by_id={s["id"]:s for s in selections}
        for slot in slots:
            original=by_id[slot["context_id"]]["originals"][slot["source_method"]]
            self.assertEqual(study.physical_request(slot["request"]),study.physical_request(original))
        slots[0]["request"]["selected_q14"][0]=999
        self.assertNotEqual(slots[0]["request"]["selected_q14"],selections[0]["originals"]["current"]["selected_q14"])

    def test_each_selection_cannot_change_source_joint_angles(self):
        layouts,selections,_=experiment()
        for field in ("selection","previous_selection"):
            bad=deepcopy(selections);bad[0][field]["request"]["selected_q10"][0]+=.001
            with self.assertRaises(ValueError):study.slots_for_selections(layouts,bad)

    def test_native_packets_keep_source_namespaces_and_adapter_identity(self):
        _,_,slots=experiment()
        packets=study.native_schedule({},slots)
        self.assertTrue(all(len(p["request_ids"])<=32 for p in packets))
        ids=[i for p in packets for i in p["request_ids"]]
        self.assertEqual(len(ids),72)
        self.assertEqual(set(ids),{s["id"] for s in slots})
        self.assertEqual({p["method"] for p in packets},set(study.METHODS))
        self.assertEqual({p["adapter"] for p in packets},{"reference","direct_first"})
        by_id={s["id"]:s for s in slots}
        for p in packets:
            self.assertTrue(all((by_id[i]["method"],by_id[i]["source_method"])==(p["method"],p["source_method"]) for i in p["request_ids"]))

    def test_bad_release_identity_or_incomplete_schedule_rejected(self):
        _,_,slots=experiment()
        for bad in (slots[:-1],slots+[slots[0]]):
            with self.assertRaises(ValueError):study.native_schedule({},bad)
        bad=deepcopy(slots);bad[0]["source_method"]="other"
        with self.assertRaises(ValueError):study.native_schedule({},bad)
        bad=deepcopy(slots);bad[0]["request"]["context_resolution_file"]="../bad.json"
        with self.assertRaises(ValueError):study.native_schedule({},bad)

    def test_denominators_and_controls_separate(self):
        layouts,_,slots=experiment();rows=observed(slots)
        rows.append(dict(id="control",adapter_directory="native-controls",board_first_score=dict(route_success=True)))
        result=study.summarize(layouts,slots,rows)
        self.assertEqual(result["methods"]["previous"]["captures"],21)
        self.assertEqual(result["methods"]["expanded"]["captures"],0)
        self.assertEqual(result["methods"]["revised"]["captures"],12)
        self.assertEqual(result["methods"]["revised"]["confirmed_positions"],4)
        self.assertEqual(len(result["positions"]),8)

    def test_incomplete_duplicate_and_invalid_capture_evidence_rejected(self):
        layouts,_,slots=experiment();rows=observed(slots)
        for bad in (rows[:-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):study.summarize(layouts,slots,bad)
        rows[0]["board_first_score"]["invalid_physics"]=True
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows)

    def test_target_cohort_keeps_all_five_losses_and_three_gains(self):
        layouts,_,_=experiment()
        positions=[dict(id=l["id"],captures=dict(current=l["diagnostic_role"]=="loss",expanded=l["diagnostic_role"]!="loss")) for l in layouts]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"report.json").write_text(json.dumps(dict(comparison=dict(positions=positions))))
            (path/"layouts.json").write_text(json.dumps(dict(layouts=layouts)))
            self.assertEqual(study.changed_layouts(path),layouts)
            positions[0]["captures"]["expanded"]=True
            (path/"report.json").write_text(json.dumps(dict(comparison=dict(positions=positions))))
            with self.assertRaises(ValueError):study.changed_layouts(path)


    def test_preceding_binding_requires_same_original_source_and_targets(self):
        from sircus.mjlab.board_recontact_plan import description
        layouts,selections,_=experiment()
        old_cases=[dict(id=c["id"],bucket_xy_m=c["bucket_xy_m"],role=c["role"],originals=c["originals"],selection=c["previous_selection"]) for c in selections]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source";previous=root/"previous"
            source.mkdir();previous.mkdir()
            original={k:{"fixture":k} for k in ("scene","identity","parent","physics_substeps","scoring_version","flight_ranking")}
            (source/"contract.json").write_text(json.dumps(original))
            binding={"study":"bound-original","manifest_sha256":"bound-manifest"}
            contract=dict(original,version="sircus-board-recontact-study-v1",source_parent=binding,correction_rule=description())
            (previous/"contract.json").write_text(json.dumps(contract))
            (previous/"selection.json").write_text(json.dumps(old_cases))
            receipt=root/"audit.json";receipt.write_text(json.dumps(dict(version="sircus-board-recontact-independent-audit-v1",stage="audit")))
            a=SimpleNamespace(source_study=source,preceding_study=previous,preceding_audit=receipt)
            with patch("sircus.mjlab.preserved_shot_study.audited_binding",return_value={"authenticated":True}) as verify:
                auth,cases=study.preceding_selections(a,binding,layouts)
                self.assertEqual(len(cases),8);self.assertTrue(auth["authenticated"])
                verify.assert_called_once_with(previous,receipt)
                with self.assertRaisesRegex(ValueError,"same original source"):
                    study.preceding_selections(a,{"changed":True},layouts)
                bad=deepcopy(old_cases);bad[0]["bucket_xy_m"][0]+=.001
                (previous/"selection.json").write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,"coordinates"):
                    study.preceding_selections(a,binding,layouts)

if __name__=="__main__":unittest.main()
