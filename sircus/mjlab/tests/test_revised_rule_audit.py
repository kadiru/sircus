"""Independent frozen-rule, proof-source, timing and complete native accounting."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sircus.mjlab import revised_rule_audit as audit
from sircus.mjlab.benchmark_verify import Checks, EvidenceError, digest, sha

HAVE_TORCH=importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    from sircus.mjlab import revised_rule_study as study
    from sircus.mjlab.tests.test_revised_rule_study import case_for, execution, Ranker


def accounting():
    layouts=[dict(id=f"p{i}",bucket_xy_m=[i*.01,0.]) for i in range(50)]
    slots=[];rows=[];plans=[]
    for i,layout in enumerate(layouts):
        for method in audit.METHODS:
            identity=layout['id']+'-'+method;admitted=not(i==0 and method=='revised')
            slots.append(dict(id=identity,context_id=layout['id'],method=method,request={} if admitted else None))
            plans.append(dict(variant=method,site=dict(layout=layout,decision_latency_s=float(i+1),request_wall_s=float(i+2))))
            if admitted:rows.append(dict(id=identity,adapter_directory='native-current',board_first_scalar_audit_passed=True,
                board_first_score=dict(route_success=i%2==0,invalid_physics=False)))
    return layouts,slots,rows,plans


class RevisedRuleAuditCoreTests(unittest.TestCase):
    def test_all_fifty_positions_include_setup_declines_and_misses(self):
        args=accounting();result=audit.independent_summary(*args)
        self.assertEqual(result['methods']['revised']['captures'],24)
        self.assertEqual(result['methods']['revised']['capture_rate'],24/50)
        self.assertEqual(result['methods']['revised']['setup_rejections'],1)
        self.assertEqual(result['methods']['revised']['releases'],49)
        self.assertEqual(result['methods']['revised']['flight_misses'],25)
        self.assertEqual(result['paired'],dict(both=24,current_only=1,revised_only=0,neither=25))
        self.assertEqual(result['methods']['revised']['p90_request_s'],46.)
        bad=deepcopy(args);bad[2][1]['board_first_score'].update(route_success=False,invalid_physics=True)
        changed=audit.independent_summary(*bad)
        self.assertEqual(changed['methods']['current']['invalid_physics'],1)
        self.assertEqual(changed['methods']['current']['positions'],50)

    def test_no_missing_duplicate_extra_or_unscored_native_attempts(self):
        args=accounting()
        for mutation in ('duplicate','missing','unscored','invalid_capture','unplanned'):
            bad=deepcopy(args)
            if mutation=='duplicate':bad[2].append(bad[2][0])
            elif mutation=='missing':bad[2].pop()
            elif mutation=='unscored':bad[2][0]['board_first_scalar_audit_passed']=False
            elif mutation=='invalid_capture':bad[2][0]['board_first_score']['invalid_physics']=True
            else:bad[2][0]['id']='hidden-extra-drop'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):audit.independent_summary(*bad)
        bad=deepcopy(args);bad[1][-1]=bad[1][0]
        with self.assertRaises(ValueError):audit.independent_summary(*bad)
        bad=deepcopy(args);bad[3].pop()
        with self.assertRaises(ValueError):audit.independent_summary(*bad)

    def test_existing_computational_sources_must_remain_identical(self):
        old={k:'a'*64 for k in ('sircus/mjlab/uncertain_flight_plan.py','sircus/mjlab/board_recontact_plan.py',
                              'sircus/mjlab/intergrid_flight_ranker.py','sircus/mjlab/board_first_score.py')}
        current=dict(old,**{'sircus/mjlab/revised_rule_audit.py':'b'*64})
        audit.verify_retained_source(old,current,Checks())
        for key in old:
            bad=dict(current);bad[key]='c'*64
            with self.assertRaises(EvidenceError):audit.verify_retained_source(old,bad,Checks())

    def test_transitive_source_proofs_are_bound_before_any_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);native=root/'native-expanded'
            def save(name,value):
                p=native/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return sha(p)
            deepest=save('resolution/deep.json',dict(checked=True))
            nested=save('resolution/nested.json',dict(fallback=dict(file='resolution/deep.json',sha256=deepest)))
            context=save('context/a.json',dict(checked=True))
            connection=save('connection/b.json',dict(fallback_resolution_file='resolution/nested.json',fallback_resolution_sha256=nested))
            selections=[dict(originals=dict(current=None,expanded=dict(context_resolution_file='context/a.json',context_resolution_sha256=context,
                prepared_connection_file='connection/b.json',prepared_connection_sha256=connection)))]
            bindings={p.relative_to(root).as_posix():sha(p) for p in root.rglob('*.json')}
            self.assertEqual(audit.verify_transitive_proofs(root,selections,bindings,Checks()),dict(sorted(bindings.items())))
            bad=dict(bindings);bad.pop('native-expanded/resolution/deep.json')
            with self.assertRaises(EvidenceError):audit.verify_transitive_proofs(root,selections,bad,Checks())
            (native/'resolution/deep.json').write_text('{"changed":true}')
            with self.assertRaises(EvidenceError):audit.verify_transitive_proofs(root,selections,bindings,Checks())

    def test_preflight_binds_every_input_and_both_checkpoint_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'study';output.mkdir()
            for name in ('contract.json','selection.json','plans.json','comparison-plans.json','current-checkpoint.json','dependency.json'):
                (output/name).write_text('{}')
            bindings={p.name:sha(p) for p in output.iterdir()}
            (output/'choices.json').write_text(json.dumps(dict(bindings=bindings)))
            expected=dict(bindings,**{'choices.json':sha(output/'choices.json')})
            receipt=dict(version=audit.VERSION,study_version=audit.STUDY_VERSION,stage='preflight',status='passed',checks_count=1,
                frozen_before_test=True,preparation_manifest_sha256=digest(expected),checkpoint_sha256={m:sha(output/'current-checkpoint.json') for m in audit.METHODS})
            for key,name in (('contract_sha256','contract.json'),('choices_sha256','choices.json'),('selection_sha256','selection.json'),
                             ('raw_plans_sha256','plans.json'),('comparison_plans_sha256','comparison-plans.json')):receipt[key]=sha(output/name)
            external=root/'receipt.json';external.write_text(json.dumps(receipt));a=SimpleNamespace(output=output,preflight_output=external)
            self.assertEqual(audit.require_preflight(a),receipt)
            (output/'dependency.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'input changed'):audit.require_preflight(a)


@unittest.skipUnless(HAVE_TORCH,'Existing native study imports require PyTorch; covered in pinned Ubuntu environment')
class RevisedRuleAuditProducerTests(unittest.TestCase):
    def test_independent_truth_table_and_availability_preserve_exact_commands(self):
        for current,expanded in ((True,True),(True,False),(False,True),(False,False)):
            _,case,_=case_for(current=current,expanded=expanded)
            audit.verify_available_selection(case['originals'],case['selection'],Ranker(),Checks())
            bad=deepcopy(case['selection']);bad['reason']='invented'
            with self.assertRaises(EvidenceError):audit.verify_available_selection(case['originals'],bad,Ranker(),Checks())
            if case['selection']['request'] is not None:
                bad=deepcopy(case['selection']);bad['request']['selected_q14'][0]+=.01
                with self.assertRaises(EvidenceError):audit.verify_available_selection(case['originals'],bad,Ranker(),Checks())

    def test_raw_checked_commands_cannot_be_replaced_by_forecast_only_values(self):
        _,case,_=case_for();bad=deepcopy(case['selection'])
        bad['request']['values'][4]+=.05
        with self.assertRaises(EvidenceError):audit.verify_available_selection(case['originals'],bad,Ranker(),Checks())
        bad=deepcopy(case['selection']);bad['predictions']['expanded']['score_m']=1.
        with self.assertRaises(EvidenceError):audit.verify_available_selection(case['originals'],bad,Ranker(),Checks())

    def test_timing_is_actual_elapsed_and_not_double_counted_or_cpu_usage(self):
        _,case,raw=case_for();t=case['timing']
        audit.verify_timing(t,raw['current'],raw['expanded'],Checks())
        self.assertEqual(audit.timing_protocol(),study.timing_description())
        self.assertEqual(t['revised_request_s'],6.25)
        self.assertEqual(t['revised_composite_request_s'],5.75)
        for key in ('revised_request_s','revised_decision_s','lane_request_sum_s','pair_wall_s','pair_planning_wall_s','selection_s'):
            bad=deepcopy(t);bad[key]+=.25
            with self.subTest(key=key),self.assertRaises(EvidenceError):audit.verify_timing(bad,raw['current'],raw['expanded'],Checks())
        bad=deepcopy(t);bad['selection_s']=float('nan')
        with self.assertRaises(EvidenceError):audit.verify_timing(bad,raw['current'],raw['expanded'],Checks())
        bad=deepcopy(t);bad['lane_clock']['current']['finished_offset_s']=7.
        with self.assertRaises(EvidenceError):audit.verify_timing(bad,raw['current'],raw['expanded'],Checks())

    def test_all_raw_proof_sources_remain_correct_when_revised_selects_expanded(self):
        cases=[case_for('p'+str(i),bool(i%2),current=i!=0,expanded=i!=1) for i in range(50)]
        layouts=[c[0] for c in cases];decisions=[c[1] for c in cases]
        slots=audit.independent_slots(layouts,decisions)
        self.assertEqual(slots,study.slots_for_selections(layouts,decisions))
        order,_=study.schedule(layouts);contract=execution(order)
        self.assertEqual(audit.expected_schedule(contract,slots),study.native_schedule(contract,slots))
        ids=[i for p in audit.expected_schedule(contract,slots) for i in p['request_ids']]
        self.assertEqual(len(ids),99);self.assertEqual(len(set(ids)),99)
        bad=deepcopy(slots);bad[2]['source_method']='expanded'
        with self.assertRaises(ValueError):audit.expected_schedule(contract,bad)
        bad=deepcopy(slots);bad[-1]=bad[0]
        with self.assertRaises(ValueError):audit.expected_schedule(contract,bad)
        bad=deepcopy(slots);bad[0]['source_method']='current'
        with self.assertRaises(ValueError):audit.expected_schedule(contract,bad)

    def test_timing_summary_and_outcome_summary_independently_match(self):
        cases=[case_for('p'+str(i))[1] for i in range(50)]
        self.assertEqual(audit.independent_timing_summary(cases),study.summarize_timing(cases))
        args=accounting();self.assertEqual(audit.independent_summary(*args),study.summarize(*args))
        with self.assertRaises(ValueError):audit.independent_timing_summary(cases[:-1])

    def test_full_decision_reconstruction_detects_changed_comparison_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);layout,case,raw=case_for();layouts=[layout]
            def save(name,value):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
            save('calibration.json',dict(score_config={}))
            save('selection.json',[case]);save('selection-receipts/p0.json',case)
            comparison=study.compose_position(layout,raw,case);save('comparison-plans.json',comparison)
            plans=[dict(variant=m,site=raw[m]) for m in audit.RAW_METHODS]
            with patch('sircus.mjlab.uncertain_flight_plan.UncertainFlightRanker',return_value=Ranker()):
                result=audit.verify_decisions(root,layouts,plans,dict(scene={},flight_ranking=dict(rule={})),None,Checks())
                self.assertEqual(result[2],study.slots_for_selections(layouts,[case]))
                changed=deepcopy(comparison);changed[1]['site']['choice']['request']['selected_q14'][0]+=.01
                save('comparison-plans.json',changed)
                with self.assertRaises(EvidenceError):audit.verify_decisions(root,layouts,plans,dict(scene={},flight_ranking=dict(rule={})),None,Checks())


if __name__=='__main__':unittest.main()
