"""Fresh comparison accounting, immutable choices, real timing and proof sources."""
from copy import deepcopy
import json
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

HAVE_TORCH=importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    from sircus.mjlab import revised_rule_study as study
from sircus.mjlab.benchmark_verify import digest, sha
from sircus.mjlab.tests.test_postik_ranker_plan import fixture
from sircus.mjlab.uncertain_flight_plan import select_predictions


def originals(identity="p0", direct=False):
    f=json.loads(json.dumps(fixture(mode="direct_first" if direct else "reference")).replace("p0",identity))
    current=f["choice"]["request"]
    expanded=deepcopy(current);expanded["values"][4]+=.02;expanded["id"]+="-expanded"
    return f["layout"],dict(current=current,expanded=expanded)


class Ranker:
    def select(self,current,expanded):
        return select_predictions(current,expanded,dict(current=dict(supported=False,score_m=None),expanded=dict(supported=True,score_m=.02)))


def case_for(identity="p0", direct=False, current=True, expanded=True):
    layout,requests=originals(identity,direct)
    if not current:requests["current"]=None
    if not expanded:requests["expanded"]=None
    selected=study.select_available(requests,Ranker())
    raw={m:dict(layout=layout,method="warm_early",status="completed",choice=dict(context_id=identity,request=r),
                decision_latency_s=4. if m=="current" else 5.,request_wall_s=4.5 if m=="current" else 5.5) for m,r in requests.items()}
    clock=dict(current=dict(started_offset_s=.1,finished_offset_s=4.7,wall_s=4.6),
               expanded=dict(started_offset_s=.2,finished_offset_s=5.8,wall_s=5.6))
    timing=study.position_timing(raw,clock,6.,6.25)
    case=dict(id=identity,bucket_xy_m=layout["bucket_xy_m"],originals=requests,selection=selected,timing=timing)
    return layout,case,raw


def execution(order):
    return dict(processing_order=order,native_execution=dict(version=study.NATIVE_SCHEDULE_VERSION,
        batch_size=32,method_order=list(study.METHODS),source_order=list(study.RAW_METHODS),adapter_order=list(study.NATIVE_ADAPTERS)))


@unittest.skipUnless(HAVE_TORCH,"Existing native study imports require PyTorch; covered in pinned Ubuntu environment")
class RevisedRuleStudyTests(unittest.TestCase):
    def test_seeded_raw_lane_submission_order_and_fresh_ids(self):
        layouts=[dict(id=f"revised-rule-test-{i:02d}") for i in range(50)]
        order,methods=study.schedule(layouts)
        self.assertEqual(len(set(order)),50)
        self.assertEqual(sum(v[0]=="current" for v in methods.values()),25)
        self.assertTrue(all(set(v)==set(study.RAW_METHODS) for v in methods.values()))
        self.assertEqual((order,methods),study.schedule(layouts))
        self.assertNotEqual(study.SEED,2026120801)

    def test_both_checked_calls_frozen_rule_and_does_not_mutate_commands(self):
        _,req=originals();saved=deepcopy(req)
        selected=study.select_available(req,Ranker())
        self.assertEqual(selected["selected"],"expanded")
        self.assertEqual(selected["availability_mode"],"both_checked")
        self.assertEqual(selected["request"],req["expanded"])
        self.assertEqual(req,saved)
        class Corrupt:
            def select(self,a,b):
                result=Ranker().select(a,b);result["request"]["selected_q10"][0]+=.1;return result
        with self.assertRaisesRegex(ValueError,"changed a checked command"):study.select_available(req,Corrupt())

    def test_missing_choice_adapter_never_invents_forecast(self):
        _,req=originals()
        class Forbidden:
            def select(self,*a):raise AssertionError("No paired comparison exists")
        for missing,expected in (("current","expanded"),("expanded","current")):
            own=deepcopy(req);own[missing]=None
            result=study.select_available(own,Forbidden())
            self.assertEqual(result["selected"],expected)
            self.assertEqual(result["reason"],"only_"+expected+"_checked")
            self.assertEqual(result["predictions"],{})
        result=study.select_available(dict(current=None,expanded=None),Forbidden())
        self.assertIsNone(result["selected"]);self.assertIsNone(result["request"])
        self.assertEqual(result["reason"],"neither_checked")

    def test_timing_retains_actual_staggered_pair_wall_separately_from_composite(self):
        _,case,raw=case_for();t=case["timing"]
        self.assertEqual(t["selection_s"],.25)
        self.assertEqual(t["revised_decision_s"],5.25)
        self.assertEqual(t["revised_request_s"],6.25)
        self.assertEqual(t["pair_wall_s"],6.25)
        self.assertEqual(t["pair_planning_wall_s"],6.)
        self.assertEqual(t["revised_composite_request_s"],5.75)
        self.assertEqual(t["lane_request_sum_s"],10.)
        self.assertGreater(t["revised_request_s"],t["revised_composite_request_s"])
        with self.assertRaises(ValueError):study.position_timing(raw,t["lane_clock"],5.,5.25)
        with self.assertRaises(ValueError):study.position_timing(raw,t["lane_clock"],6.,float("nan"))
        changed=deepcopy(t["lane_clock"]);changed["current"]["wall_s"]+=.1
        with self.assertRaises(ValueError):study.position_timing(raw,changed,6.,6.25)

    def test_comparison_sites_keep_current_and_selected_physical_choice(self):
        layout,case,raw=case_for();before=deepcopy(raw)
        plans=study.compose_position(layout,raw,case)
        self.assertEqual(plans[0],dict(variant="current",site=raw["current"]))
        self.assertEqual(plans[1]["site"]["choice"]["request"],case["originals"]["expanded"])
        self.assertEqual(plans[1]["site"]["request_wall_s"],6.25)
        self.assertEqual(raw,before)
        case["selection"]["request"]["selected_q14"][0]+=.01
        with self.assertRaises(ValueError):study.compose_position(layout,raw,case)

    def test_slots_keep_current_even_when_revised_selects_expanded(self):
        layout,case,_=case_for();slots=study.slots_for_selections([layout],[case])
        self.assertEqual([s["source_method"] for s in slots],["current","expanded"])
        for slot in slots:
            original=case["originals"][slot["source_method"]]
            self.assertEqual(slot["source_request_sha256"],digest(original))
            self.assertEqual({k:v for k,v in slot["request"].items() if k not in ("id","method")},
                             {k:v for k,v in original.items() if k not in ("id","method")})
        with self.assertRaises(ValueError):study.slots_for_selections([layout],[case,case])

    def test_schedule_preserves_declines_and_exact_source_adapter_namespaces(self):
        cases=[case_for("p"+str(i),bool(i%2),current=i!=0,expanded=i!=1) for i in range(50)]
        layouts=[x[0] for x in cases];selections=[x[1] for x in cases]
        slots=study.slots_for_selections(layouts,selections)
        order,_=study.schedule(layouts);packets=study.native_schedule(execution(order),slots)
        lookup={s["id"]:s for s in slots};ids=[i for p in packets for i in p["request_ids"]]
        self.assertEqual(len(slots),100);self.assertEqual(len(ids),99)
        self.assertEqual(len(set(ids)),99)
        for packet in packets:
            self.assertLessEqual(len(packet["request_ids"]),32)
            self.assertTrue(all((lookup[i]["method"],lookup[i]["source_method"])==(packet["method"],packet["source_method"]) for i in packet["request_ids"]))
        bad=deepcopy(slots);bad[0]["source_method"]="current"
        with self.assertRaises(ValueError):study.native_schedule(execution(order),bad)
        self.assertEqual(len(study.planned_requests(execution(order),slots)["current"]),49)
        self.assertEqual(len(study.planned_requests(execution(order),slots)["revised"]),50)

    def test_cache_sequence_is_shared_when_current_and_revised_use_same_source(self):
        pair={m:SimpleNamespace(adapter=SimpleNamespace(packet=0)) for m in study.NATIVE_ADAPTERS}
        sequence=[]
        for mode in ("reference","direct_first","reference","direct_first"):
            engine=study.native_engine(pair,mode);sequence.append(engine.adapter.packet);engine.adapter.packet+=1
        self.assertEqual(sequence,[0,1,2,3])

    def test_all50_denominator_includes_setup_declines_and_native_misses(self):
        layouts=[dict(id=f"p{i}",bucket_xy_m=[i*.01,0.]) for i in range(50)]
        slots=[];rows=[];plans=[]
        for i,l in enumerate(layouts):
            for method in study.METHODS:
                identity=l["id"]+"-"+method;admitted=not(i==0 and method=="revised")
                slots.append(dict(id=identity,context_id=l["id"],method=method,request={} if admitted else None))
                plans.append(dict(variant=method,site=dict(decision_latency_s=float(i+1),request_wall_s=float(i+2))))
                if admitted:rows.append(dict(id=identity,adapter_directory="native-current",board_first_scalar_audit_passed=True,
                    board_first_score=dict(route_success=i%2==0,invalid_physics=False)))
        result=study.summarize(layouts,slots,rows,plans)
        self.assertEqual(result["methods"]["revised"]["captures"],24)
        self.assertEqual(result["methods"]["revised"]["capture_rate"],24/50)
        self.assertEqual(result["methods"]["revised"]["setup_rejections"],1)
        self.assertEqual(result["paired"],dict(both=24,current_only=1,revised_only=0,neither=25))
        self.assertEqual(result["methods"]["revised"]["p90_request_s"],46.)
        with self.assertRaises(ValueError):study.summarize(layouts,slots,rows+rows[:1],plans)

    def test_prepared_proof_closure_requires_nested_fallback_before_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);native=root/"native-current"
            def save(name,data):
                path=native/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data));return sha(path)
            nested=save("resolutions/nested.json",{"checked":True})
            context=save("direct-contexts/context.json",{"checked":True})
            connection=save("direct-connections/connection.json",dict(fallback_resolution=dict(file="resolutions/nested.json",sha256=nested)))
            selections=[dict(originals=dict(current=dict(context_resolution_file="direct-contexts/context.json",context_resolution_sha256=context,
                prepared_connection_file="direct-connections/connection.json",prepared_connection_sha256=connection),expanded=None))]
            found=study.prepared_proof_closure(root,selections);self.assertEqual(len(found),3)
            (native/"resolutions/nested.json").unlink()
            with self.assertRaises(FileNotFoundError):study.prepared_proof_closure(root,selections)

    def test_source_paths_derive_only_from_the_rule_parent_unless_both_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"contract.json").write_text(json.dumps(dict(source_parent=dict(study="/original",audit="/original-audit"))))
            a=SimpleNamespace(rule_study=root);study.resolve_source_args(a)
            self.assertEqual((a.source_study,a.source_audit),(Path("/original"),Path("/original-audit")))
            with self.assertRaises(ValueError):study.resolve_source_args(SimpleNamespace(rule_study=root,source_study=Path("/override")))

    def test_partial_preparation_cannot_be_restarted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"preparation").mkdir()
            with self.assertRaisesRegex(ValueError,"Prior or partial"):study.start_preparation(root,{})


if __name__=="__main__":unittest.main()
