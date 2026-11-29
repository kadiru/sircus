"""Independent same-pool inference and immutable native-command audit gates."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from sircus.mjlab import postik_ranker_audit as audit
from sircus.mjlab.postik_ranker_plan import rerank_current, slots_for_selection
from sircus.mjlab.tests.test_postik_ranker_plan import fixture, Ranker
from sircus.mjlab.benchmark_verify import Checks, EvidenceError, digest, sha
from sircus.mjlab.sweep_worker import atomic


class PostIKAuditTests(unittest.TestCase):
    def setUp(self):
        self.features = patch("sircus.mjlab.postik_ranker_model.feature",return_value=[1.,2.])
        self.probabilities = {"p0-c0":.3,"p0-c1":.8}
        self.model = patch("sircus.mjlab.postik_ranker_model.predict",side_effect=lambda model,r,p:
            dict(capture_probability=self.probabilities[r["id"]]))
        self.features.start();self.model.start()
        self.addCleanup(self.features.stop);self.addCleanup(self.model.stop)

    def evidence(self,count=2,current_index=0,mode="reference"):
        site = fixture(count,current_index,mode=mode)
        receipt = rerank_current(site,{"frozen":True},Ranker(),clock=iter([1.,1.25]).__next__)
        return site,receipt,slots_for_selection(site,receipt)

    def check(self,site,receipt,slots):
        checks = Checks()
        audit.verify_slots(slots,[dict(variant="current",site=site)],[receipt],[site["layout"]],
            1,{"frozen":True},Ranker(),checks)
        return checks

    def test_exact_same_pool_and_solved_joints_are_recomputed(self):
        site,receipt,slots = self.evidence(mode="direct_first")
        self.assertGreater(self.check(site,receipt,slots).count,10)
        self.assertEqual(slots[1]["source_method"],"current")
        self.assertNotEqual(slots[0]["request"]["selected_q10"],slots[1]["request"]["selected_q10"])
        self.assertLess(receipt["candidates"][0]["prediction"]["direct"]["arm_clearance_m"],0)

    def test_independent_probability_recomputation_detects_tampering(self):
        site,receipt,slots = self.evidence()
        receipt["candidates"][0]["capture_probability"] = .99
        with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_forecast_and_features_cannot_be_replaced_by_native_outcome(self):
        for mutate in (
            lambda r:r["candidates"][0]["prediction"].update(score_m=99.),
            lambda r:r["candidates"][0].update(feature_sha256="0"*64),
            lambda r:r.update(selection_uses_native_outcomes=True),
            lambda r:r.update(native_capture=True)):
            site,receipt,slots = self.evidence();mutate(receipt)
            with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_changed_or_hidden_candidate_cannot_enter(self):
        for mutate in (
            lambda s:s["plan"]["neural"]["admitted"][1]["selected_q10"].__setitem__(0,9.),
            lambda s:s["plan"]["neural"]["admitted"].pop(),
            lambda s:s["plan"]["neural"]["admitted"].append(deepcopy(s["plan"]["neural"]["admitted"][0]))):
            site,receipt,slots=self.evidence();mutate(site)
            with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_ties_preserve_current_and_one_candidate_cannot_change(self):
        self.probabilities={"p0-c0":.5,"p0-c1":.5}
        site,receipt,slots=self.evidence(current_index=1)
        self.check(site,receipt,slots)
        self.assertEqual(receipt["selected_source_candidate_id"],"p0-c1")
        site,receipt,slots=self.evidence(count=1)
        self.check(site,receipt,slots)
        self.assertEqual(audit.physical_request(slots[0]["request"]),audit.physical_request(slots[1]["request"]))

    def test_no_checked_shot_stays_two_counted_declines(self):
        site,receipt,slots=self.evidence(count=0)
        self.check(site,receipt,slots)
        self.assertTrue(all(s["request"] is None for s in slots))
        site["status"]="error"
        with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_cannot_change_a_proof_or_physical_field_on_release(self):
        for key in ("selected_q14","prepared_connection_sha256","values","arbitrary_physical_field"):
            site,receipt,slots=self.evidence()
            slots[1]["request"][key]="changed"
            with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_times_preserve_shared_cost_and_incremental_overhead(self):
        for value in (-.1,float("nan")):
            site,receipt,slots=self.evidence();receipt["timing"]["rerank_s"]=value
            with self.assertRaises(EvidenceError):self.check(site,receipt,slots)
        site,receipt,slots=self.evidence();receipt["timing"]["postik_shared_request_s"]=.25
        with self.assertRaises(EvidenceError):self.check(site,receipt,slots)

    def test_schedule_uses_current_source_for_both_methods(self):
        site,_,slots=self.evidence(mode="direct_first")
        contract=dict(processing_order=[site["layout"]["id"]],attempts_per_method_per_position=1)
        result=audit.expected_schedule(contract,slots)
        self.assertEqual([(p["method"],p["source_method"],p["adapter"]) for p in result],
                         [("current","current","direct_first"),("postik","current","direct_first")])
        with self.assertRaises(ValueError):audit.expected_schedule(contract,slots[:-1])

    def test_all_candidate_proof_bytes_are_verified_not_only_selected(self):
        site,_,_=self.evidence()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for r in site["plan"]["neural"]["admitted"]:
                for prefix in ("context_resolution","prepared_connection"):
                    path=root/r[prefix+"_file"]
                    atomic(path,dict(request=r["id"]))
                    r[prefix+"_sha256"]=sha(path)
            selected=site["plan"]["neural"]["admitted"][0]
            site["choice"]["request"]=dict(deepcopy(selected),id="p0-warm_early",method="warm_early",stratum="center")
            receipt=rerank_current(site,{"frozen":True},Ranker(),clock=iter([1.,1.25]).__next__)
            audit.verify_selection(receipt,site,{"frozen":True},Ranker(),Checks(),proof_root=root)
            atomic(root/selected["prepared_connection_file"],dict(changed=True))
            with self.assertRaises(EvidenceError):
                audit.verify_selection(receipt,site,{"frozen":True},Ranker(),Checks(),proof_root=root)

    def test_summary_includes_declines_and_invalid_physics_in_denominator(self):
        from sircus.mjlab.postik_ranker_study import summarize
        site,receipt,slots=self.evidence()
        slots[0]["request"]=None
        rows=[dict(id=slots[1]["id"],adapter_directory="native-current",
                   board_first_score=dict(route_success=False,invalid_physics=True))]
        args=([site["layout"]],slots,rows,[dict(variant="current",site=site)],[receipt])
        result=audit.independent_summary(*args)
        self.assertEqual(result,summarize(*args))
        self.assertEqual(result["methods"]["current"]["setup_rejections"],1)
        self.assertEqual(result["methods"]["postik"]["invalid_physics"],1)
        self.assertEqual(result["methods"]["postik"]["flight_misses"],0)
        with self.assertRaises(ValueError):audit.independent_summary(*args[:2],rows+rows,*args[3:])

    def test_preflight_binds_both_checkpoints_and_all_prepared_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study=root/"study";study.mkdir()
            for name in ("contract.json","current-checkpoint.json","postik-checkpoint.json","proof.json"):
                atomic(study/name,dict(name=name))
            bindings={p.name:sha(p) for p in study.iterdir()}
            atomic(study/"choices.json",dict(slots=[],bindings=bindings))
            receipt=dict(version=audit.VERSION,stage="preflight",status="passed",frozen_before_test=True,checks_count=1,
                contract_sha256=sha(study/"contract.json"),choices_sha256=sha(study/"choices.json"),
                preparation_manifest_sha256=digest(dict(bindings,**{"choices.json":sha(study/"choices.json")})),
                checkpoint_sha256={m:sha(study/(m+"-checkpoint.json")) for m in audit.METHODS})
            path=root/"preflight.json";atomic(path,receipt)
            args=SimpleNamespace(output=study,preflight_output=path)
            self.assertEqual(audit.require_preflight(args),receipt)
            atomic(study/"proof.json",dict(changed=True))
            with self.assertRaises(ValueError):audit.require_preflight(args)


if __name__=="__main__":unittest.main()
