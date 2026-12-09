"""Frozen-model protocol, fair order, exact releases and fail-closed preflight."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sircus.mjlab import confirmed_seed_study as study
from sircus.mjlab import confirmed_seed_audit as audit
from sircus.mjlab.benchmark_verify import digest, read, sha
from sircus.mjlab.sweep_worker import atomic


def execution_contract(order,method_order):
    return dict(processing_order=order,method_order=method_order,native_execution=dict(
        version=study.NATIVE_SCHEDULE_VERSION,batch_size=study.NATIVE_BATCH_SIZE,
        method_order=list(study.METHODS),adapter_order=list(study.NATIVE_ADAPTERS)))


def slots_for(layouts,mode=lambda i,m:"reference"):
    slots=[]
    for i,l in enumerate(layouts):
        for method in study.METHODS:
            identity=l["id"]+method
            namespace="resolutions" if mode(i,method)=="reference" else "direct-contexts"
            slots.append(dict(id=identity,context_id=l["id"],method=method,
                              request=dict(id=identity,context_resolution_file=namespace+"/proof.json")))
    return slots


class ConfirmedSeedStudyTests(unittest.TestCase):

    def test_balanced_order_is_seeded_and_independent_of_outcomes(self):
        layouts=[dict(id=f"p{i}", bucket_xy_m=[i/100, 0]) for i in range(50)]
        order, methods=study.schedule(layouts)
        self.assertEqual(set(order),{r["id"] for r in layouts})
        self.assertNotEqual(order,[r["id"] for r in layouts])
        self.assertEqual(sum(v[0]=="current" for v in methods.values()),25)
        self.assertTrue(all(set(v)==set(study.METHODS) for v in methods.values()))
        self.assertEqual((order,methods),study.schedule([dict(r,success=False) for r in layouts]))

    def test_release_schedule_keeps_declines_out_of_native_but_not_slots(self):
        layouts=[dict(id=f"p{i}") for i in range(4)]
        order, methods=study.schedule(layouts)
        slots=slots_for(layouts)
        next(s for s in slots if s["context_id"]=="p1" and s["method"]=="expanded")["request"]=None
        planned=study.planned_requests(execution_contract(order,methods),slots)
        self.assertEqual([r["id"] for r in planned["current"]],[identity+"current" for identity in order])
        self.assertEqual([r["id"] for r in planned["expanded"]],[identity+"expanded" for identity in order if identity!="p1"])
        self.assertEqual(len(slots),8)

    def test_batching_uses_independent_homogeneous_worlds_and_keeps_lane_order(self):
        layouts=[dict(id=f"p{i}") for i in range(50)]
        order,methods=study.schedule(layouts)
        slots=slots_for(layouts,lambda i,m:"reference" if i%3 else "direct_first")
        contract=execution_contract(order,methods)
        packets=study.native_schedule(contract,slots)
        lookup={s["id"]:s for s in slots}
        flat=[identity for packet in packets for identity in packet["request_ids"]]
        self.assertEqual((len(flat),set(flat)),(100,set(lookup)))
        self.assertLessEqual(len(packets),8)
        for packet in packets:
            self.assertTrue(0<len(packet["request_ids"])<=32)
            for identity in packet["request_ids"]:
                self.assertEqual(lookup[identity]["method"],packet["method"])
        for method in study.METHODS:
            for mode in study.NATIVE_ADAPTERS:
                actual=[identity for packet in packets if (packet["method"],packet["adapter"])==(method,mode)
                        for identity in packet["request_ids"]]
                expected=[identity+method for identity in order if (int(identity[1:])%3!=0)==(mode=="reference")]
                self.assertEqual(actual,expected)
        wrong=deepcopy(slots);wrong[1]["id"]=wrong[0]["id"]
        with self.assertRaises(ValueError):study.native_schedule(contract,wrong)

    def test_single_mode_uses_32_world_packets_then_remainders(self):
        layouts=[dict(id=f"p{i}") for i in range(50)]
        order,methods=study.schedule(layouts)
        packets=study.native_schedule(execution_contract(order,methods),slots_for(layouts))
        self.assertEqual([(p["method"],len(p["request_ids"])) for p in packets],
                         [("current",32),("expanded",32),("current",18),("expanded",18)])

    def test_adapters_share_monotonic_cache_counter_without_overwriting(self):
        pair={m:SimpleNamespace(adapter=SimpleNamespace(packet=0)) for m in study.NATIVE_ADAPTERS}
        written=[]
        for mode in ("reference","direct_first","reference","reference","direct_first"):
            engine=study.native_engine(pair,mode)
            written.append(engine.adapter.packet)
            engine.adapter.packet+=1
        self.assertEqual(written,[0,1,2,3,4])

    def test_accounting_includes_setup_declines_and_reports_nearest_rank_p90(self):
        layouts=[dict(id=f"p{i}",bucket_xy_m=[i/100,0]) for i in range(50)]
        slots=[]; rows=[]; plans=[]
        for i,layout in enumerate(layouts):
            for method in study.METHODS:
                identity=layout["id"]+method
                admitted=not(i==0 and method=="expanded")
                slots.append(dict(id=identity,context_id=layout["id"],method=method,request={} if admitted else None))
                plans.append(dict(variant=method,site=dict(decision_latency_s=float(i+1),request_wall_s=float(i+2))))
                if admitted:
                    rows.append(dict(id=identity,adapter_directory="native-"+method,board_first_scalar_audit_passed=True,
                                     board_first_score=dict(route_success=(i%2==0),invalid_physics=False)))
        result=study.summarize(layouts,slots,rows,plans)
        self.assertEqual(result["methods"]["expanded"]["captures"],24)
        self.assertEqual(result["methods"]["expanded"]["capture_rate"],24/50)
        self.assertEqual(result["methods"]["expanded"]["setup_rejections"],1)
        self.assertEqual(result["methods"]["expanded"]["p90_planning_s"],45.)
        self.assertEqual(result["methods"]["expanded"]["p90_request_s"],46.)
        self.assertEqual(result["paired"],dict(both=24,current_only=1,expanded_only=0,neither=25))
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows+rows[:1],plans)
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows[1:],plans)

    def parent_fixture(self, root):
        source=root/"parent"; source.mkdir()
        neural=root/"neural"; neural.mkdir()
        library=root/"library"; library.mkdir()
        names=(*study.COPIED,"current-checkpoint.json","expanded-checkpoint.json","fit.json",
               "train-dataset.jsonl","validation-dataset.jsonl","candidate-sources.json",
               "library-summary.json","library-manifest.json","all-positions.json","layouts.json")
        for i,name in enumerate(names):atomic(source/name,dict(marker=i))
        for name in study.COPIED:(neural/name).write_bytes((source/name).read_bytes())
        (neural/"neural-checkpoint.json").write_bytes((source/"current-checkpoint.json").read_bytes())
        for name in names:
            if name not in (*study.COPIED,"current-checkpoint.json","expanded-checkpoint.json","fit.json","layouts.json"):
                (library/name).write_bytes((source/name).read_bytes())
        atomic(source/"evidence-manifest.json",{name:sha(source/name) for name in names})
        atomic(source/"report.json",dict(status="completed",evidence_manifest_sha256=sha(source/"evidence-manifest.json")))
        proof=root/"parent-audit.json"
        atomic(proof,dict(status="passed",report_sha256=sha(source/"report.json"),evidence_manifest_sha256=sha(source/"evidence-manifest.json")))
        return SimpleNamespace(expanded_study=source, expanded_audit=proof, neural_study=neural, library=library)

    def test_current_lane_binds_archived_scene_ranking_and_deadlines(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            a=self.parent_fixture(root)
            a.current_planner_study=a.expanded_study
            a.current_planner_audit=a.expanded_audit
            (a.current_planner_study/"neural-checkpoint.json").write_bytes((a.neural_study/"neural-checkpoint.json").read_bytes())
            base=dict(scene=dict(gravity=-9.81),identity=dict(name="native64"),flight_ranking=dict(rule=dict(coefficient=.65)),
                      planning_budget_s=30.,reference_path_s=5.,early_score_m=.005,physics_substeps=64)
            atomic(a.neural_study/"contract.json",base)
            def save_contract(value):
                contract=deepcopy(value);contract["fingerprint"]=digest(contract)
                atomic(a.current_planner_study/"contract.json",contract)
                manifest=read(a.current_planner_study/"evidence-manifest.json")
                for name in ("contract.json","neural-checkpoint.json"):
                    manifest[name]=sha(a.current_planner_study/name)
                atomic(a.current_planner_study/"evidence-manifest.json",manifest)
                atomic(a.current_planner_study/"report.json",dict(status="completed",evidence_manifest_sha256=sha(a.current_planner_study/"evidence-manifest.json")))
                atomic(a.current_planner_audit,dict(status="passed",report_sha256=sha(a.current_planner_study/"report.json"),
                      evidence_manifest_sha256=sha(a.current_planner_study/"evidence-manifest.json")))
            save_contract(base)
            self.assertEqual(study.current_planner_binding(a)["configuration"]["flight_ranking"],base["flight_ranking"])
            for key,value in (("scene",{}),("identity",{}),("flight_ranking",dict(rule=dict(coefficient=.66))),
                              ("planning_budget_s",31.),("reference_path_s",6.),("early_score_m",.006),("physics_substeps",128)):
                changed=deepcopy(base);changed[key]=value;save_contract(changed)
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):study.current_planner_binding(a)

    def test_queue_expiration_retry_is_distinct_from_partial_native_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            a=SimpleNamespace(output=Path(folder))
            atomic(a.output/"report.json",dict(version=study.VERSION,status="running",phase="waiting_for_4090",gpu_wait_s=30.))
            study.record_failure(a,"run",True,TimeoutError("busy"))
            report=read(a.output/"report.json")
            self.assertEqual((report["status"],report["phase"]),("running","waiting_for_4090"))
            self.assertTrue(report["queue_expired"])
            atomic(a.output/"native-started.json",{})
            study.record_failure(a,"run",True,TimeoutError("native deadline"))
            self.assertEqual(read(a.output/"report.json")["phase"],"run_failed")

    def test_freeze_uses_one_checkpoint_and_does_not_train(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); a=self.parent_fixture(root)
            a.current_planner_study=a.neural_study
            a.parent_study=root/"controls";a.parent_study.mkdir()
            atomic(a.parent_study/"setup-home.json",dict(home=True))
            a.placement_study=root/"placement";a.placement_audit=root/"placement-audit.json"
            a.output=root/"new"
            layouts=dict(layouts=[dict(id=f"p{i}") for i in range(50)],provenance={})
            spec=dict(identity={},scene={})
            seeds=[dict(id="confirmed-1")]; binding=dict(seeds_sha256=digest(seeds),scene_sha256=digest({}),scene_identity_sha256=digest({}))
            with patch.object(study,"cpu_only"),patch.object(study,"source_inputs",return_value=(spec,{}, {},dict(flight_ranking={}),{})), \
                 patch.object(study,"fresh_layouts",return_value=layouts),patch.object(study,"current_planner_binding",return_value={}), \
                 patch("sircus.mjlab.corrected_grid.source_manifest",return_value={}), \
                 patch.dict("sys.modules", {"sircus.mjlab.intergrid_system_study":SimpleNamespace(require_storage=lambda _:None)}), \
                 patch("sircus.mjlab.confirmed_seed_plan.build_confirmed_seeds",return_value=(seeds,binding)), \
                 patch("sircus.mjlab.expanded_selector_model.fit",side_effect=AssertionError("No fitting allowed")):
                study.freeze(a)
            contract=read(a.output/"contract.json")
            self.assertFalse(contract["training_performed"])
            self.assertFalse(contract["live_default_changed"])
            self.assertEqual(contract["physics_substeps"],64)
            self.assertEqual(contract["max_native_releases"],118)
            self.assertEqual(contract["confirmed_sources_sha256"],digest(seeds))
            self.assertEqual(sha(a.output/"current-checkpoint.json"),sha(a.neural_study/"neural-checkpoint.json"))
            self.assertFalse((a.output/"expanded-checkpoint.json").exists())


    def test_read_only_auditor_revision_cannot_change_planning_or_native_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); old=root/"old"; new=root/"new"
            names=(*study.AUDITOR_ONLY_MODULES,"sircus/mjlab/confirmed_seed_plan.py")
            for directory in (old,new):
                for name in names:
                    path=directory/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("original")
            contract=dict(source_sha256={name:sha(old/name) for name in names})
            (new/study.AUDITOR_ONLY_MODULES[0]).write_text("auditor rounding correction")
            for stage in ("preflight","audit"):
                result=study.verify_source_bindings(contract,new,old,stage)
                self.assertTrue(result["original_producer_verified"])
            for stage in ("freeze","prepare","run","finalize"):
                with self.assertRaises(ValueError):study.verify_source_bindings(contract,new,old,stage)
            (new/names[-1]).write_text("different planner")
            with self.assertRaises(ValueError):study.verify_source_bindings(contract,new,old,"preflight")

if __name__ == "__main__":
    unittest.main()
