"""Fresh-position display preserves outcomes, frozen sources and measured cost."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from sircus.mjlab import revised_rule_publish as pub
from sircus.mjlab.benchmark_verify import digest,sha


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.study=self.root/'study';self.study.mkdir();self.audit=self.root/'audit.json'
        self.layouts=[dict(id=f'fresh-{i:02d}',bucket_xy_m=[i/100,.05]) for i in range(50)]
        self.write('layouts.json',dict(layouts=self.layouts));self.write('current-checkpoint.json',dict(frozen='same model'))
        seeds=[dict(id=f'confirmed-{i}') for i in range(22)]
        self.write('confirmed-seeds.json',seeds);self.write('confirmed-source-binding.json',dict(confirmed_sources_sha256=digest(seeds)))
        frozen={p.name:sha(p) for p in self.study.iterdir()}
        self.contract=dict(version=pub.STUDY_VERSION,training_performed=False,live_default_changed=False,matched_controls=18,max_native_releases=118,
            methods=list(pub.METHODS),test_positions=50,physics_substeps=64,attempts_per_method_per_position=1,
            scoring_version='sircus-board-first-native-capture-v4',planning_budget_s=30.,frozen_inputs=frozen,confirmed_settings_count=22,confirmed_sources_sha256=digest(seeds))
        self.contract['fingerprint']=digest(self.contract);self.write('contract.json',self.contract)
        self.slots=[];self.rows=[];self.plans=[];self.raw_plans=[];self.selections=[];self.labels={}
        for i,l in enumerate(self.layouts):
            current_d=5+.1*i;expanded_d=4+.2*i;selection_s=.05+i*.001
            current_r=current_d+1;expanded_r=expanded_d+1;pair_planning=max(current_r,expanded_r)+.4
            timing=dict(selection_s=selection_s,current_decision_s=current_d,expanded_decision_s=expanded_d,current_request_s=current_r,expanded_request_s=expanded_r,
                revised_decision_s=max(current_d,expanded_d)+selection_s,revised_request_s=pair_planning+selection_s,pair_wall_s=pair_planning+selection_s,
                pair_planning_wall_s=pair_planning,revised_composite_request_s=max(current_r,expanded_r)+selection_s,lane_request_sum_s=current_r+expanded_r)
            originals={m:(dict(id=l['id']+'-'+m,context_id=l['id'],bucket_xy_m=l['bucket_xy_m'],values=[.5,.1,.3,28,.26+(m=='expanded')*.01],method=m) if i<(47 if m=='current' else 48) else None) for m in ('current','expanded')}
            source='current' if i==0 else 'expanded' if originals['expanded'] else None
            self.selections.append(dict(id=l['id'],bucket_xy_m=l['bucket_xy_m'],originals=originals,timing=timing,
                selection=dict(selected=source,request=copy.deepcopy(originals[source]) if source else None,reason='supported_challenger_margin_exceeds_threshold_with_unknown_baseline')))
            for m in ('current','expanded'):
                self.raw_plans.append(dict(variant=m,site=dict(layout=l,decision_latency_s=timing[m+'_decision_s'],request_wall_s=timing[m+'_request_s'])))
            for method in pub.METHODS:
                identity=l['id']+'-'+method;chosen='current' if method=='current' else source;original=originals[chosen] if chosen else None
                admitted=original is not None;capture=(i<35 if method=='current' else i<37 and i!=3);invalid=method=='revised' and i==46
                slot=dict(id=identity,context_id=l['id'],method=method,source_method=chosen,
                    request=dict(copy.deepcopy(original),id=identity,method=method) if original else None)
                self.slots.append(slot)
                self.labels[l['id'],method]='setup refused' if not admitted else 'invalid physics' if invalid else 'capture' if capture else 'flight miss'
                self.plans.append(dict(variant=method,site=dict(layout=l,decision_latency_s=timing[method+'_decision_s'],request_wall_s=timing[method+'_request_s'])))
                if admitted:self.rows.append(dict(id=identity,adapter_directory='native-'+chosen,result_method=method,source_method=chosen,native_release=True,board_first_scalar_audit_passed=True,
                    board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',route_success=capture,invalid_physics=invalid,
                        whole_ball_entry=capture,max_retention_s=1. if capture else 0.,route_class=pub.ROUTES[i%len(pub.ROUTES)] if capture else 'not_captured')))
        for i in range(18):self.rows.append(dict(id=f'control-{i}',adapter_directory='native-controls',native_release=True,board_first_scalar_audit_passed=True,board_first_score=dict(invalid_physics=False)))
        self.write('plans.json',self.raw_plans);self.write('comparison-plans.json',self.plans);self.write('selection.json',self.selections)
        bindings=dict(frozen,**{n:sha(self.study/n) for n in ('contract.json','plans.json','comparison-plans.json','selection.json')})
        self.write('choices.json',dict(slots=self.slots,bindings=bindings));self.write('native-started.json',dict(bindings=dict(bindings,**{'choices.json':sha(self.study/'choices.json')})))
        self.write_rows()
        paired=dict(both=0,current_only=0,revised_only=0,neither=0)
        for l in self.layouts:
            a,b=[self.labels[l['id'],m]=='capture' for m in pub.METHODS];paired['both' if a and b else 'current_only' if a else 'revised_only' if b else 'neither']+=1
        methods={}
        for m in pub.METHODS:
            labels=[self.labels[l['id'],m] for l in self.layouts];stats={}
            for field,suffix in (('decision_latency_s','planning_s'),('request_wall_s','request_s')):
                stats.update({k+'_'+suffix:v for k,v in pub.statistics([p['site'][field] for p in self.plans if p['variant']==m]).items()})
            methods[m]=dict(positions=50,captures=labels.count('capture'),releases=50-labels.count('setup refused'),setup_rejections=labels.count('setup refused'),
                flight_misses=labels.count('flight miss'),invalid_physics=labels.count('invalid physics'),**stats)
        self.report=dict(version=pub.STUDY_VERSION,status='completed',phase='completed',native_completed=True,comparison=dict(methods=methods,paired=paired),
            gpu_wait_s=120.,gpu_lease_s=60.,controls={p:dict(status='passed',board_first_passed=True) for p in ('controls_pre','controls_post')})
        self.write('report.json',self.report)
        self.receipt=dict(version=pub.AUDIT_VERSION,status='passed',checks_count=900,frozen_before_test=True,comparison=copy.deepcopy(self.report['comparison']),checkpoint_sha256={m:sha(self.study/'current-checkpoint.json') for m in pub.METHODS})
        self.seal()

    def tearDown(self):self.tmp.cleanup()
    def write(self,name,value):(self.study/name).write_text(json.dumps(value))
    def write_rows(self):(self.study/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
    def seal(self):
        self.write('evidence-manifest.json',{p.name:sha(p) for p in self.study.iterdir() if p.name not in ('report.json','evidence-manifest.json')})
        for key,name in {'report_sha256':'report.json','evidence_manifest_sha256':'evidence-manifest.json','contract_sha256':'contract.json','choices_sha256':'choices.json','native_started_sha256':'native-started.json',
                         'selection_sha256':'selection.json','raw_plans_sha256':'plans.json','comparison_plans_sha256':'comparison-plans.json'}.items():self.receipt[key]=sha(self.study/name)
        self.audit.write_text(json.dumps(self.receipt))

    def test_final_counts_include_declines_invalid_and_source_choices(self):
        result=pub.compose(self.study,self.audit)
        self.assertEqual(result['native_releases'],113);self.assertEqual([m['captures'] for m in result['methods']],[35,36])
        self.assertEqual([m['setup_rejections'] for m in result['methods']],[3,2]);self.assertEqual([m['invalid_physics'] for m in result['methods']],[0,1])
        self.assertEqual(result['paired'],dict(both=34,current_only=1,revised_only=2,neither=13))
        self.assertEqual(result['results'][0]['revised']['source_method'],'current');self.assertEqual(result['results'][1]['revised']['source_method'],'expanded')
        self.assertEqual(result['results'][49]['revised']['source_method'],None)
        self.assertFalse(result['training_performed']);self.assertFalse(result['live_default_changed'])
        self.assertNotIn(str(self.root),json.dumps(result))
        output=self.root/'display.json';pub.save(self.study,self.audit,output);self.assertEqual(json.loads(output.read_text()),result)

    def test_timing_uses_actual_pair_elapsed_and_discloses_shared_unequal_cost(self):
        result=pub.compose(self.study,self.audit);cost=result['timing_cost']
        self.assertTrue(cost['shared_current_lane']);self.assertFalse(cost['equal_cpu_cost']);self.assertEqual(cost['parallel_lanes'],2)
        self.assertEqual(result['methods'][1]['request_s'],pub.statistics([s['timing']['pair_wall_s'] for s in self.selections]))
        self.assertGreater(result['methods'][1]['request_s']['mean'],cost['revised_composite_request_s']['mean'])
        self.assertIn('not an equal-CPU-cost comparison',result['protocol'])

    def test_changed_evidence_or_unverified_results_cannot_publish(self):
        for name in ('selection.json','comparison-plans.json','plans.json','choices.json','rows.jsonl','confirmed-seeds.json','current-checkpoint.json'):
            p=self.study/name;old=p.read_bytes();p.write_bytes(old+b' ')
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
            p.write_bytes(old)
        for changes in ({'status':'pending'},{'frozen_before_test':False},{'report_sha256':'0'*64},{'checks_count':0},{'raw_plans_sha256':'0'*64}):
            self.audit.write_text(json.dumps(dict(self.receipt,**changes)))
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_retention_accepts_roundoff_but_rejects_short_capture(self):
        for retained,valid in ((1.-2e-16,True),(1.-1e-6,False)):
            self.rows[0]['board_first_score']['max_retention_s']=retained;self.write_rows();self.seal()
            if valid:self.assertEqual(pub.compose(self.study,self.audit)['methods'][0]['captures'],35)
            else:
                with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_outcome_source_and_native_validity_are_not_interchangeable(self):
        for key,value in (('source_method','expanded'),('result_method','revised'),('native_release',False),('board_first_scalar_audit_passed',False)):
            before=self.rows[0][key];self.rows[0][key]=value;self.write_rows();self.seal()
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
            self.rows[0][key]=before
        self.rows[0]['board_first_score']['route_class']='invented';self.write_rows();self.seal()
        with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_statistics_and_protected_output(self):
        self.assertEqual(pub.percent90([0,10]),10)
        for values in ([],[True],[-1],[float('nan')]):
            with self.assertRaises(ValueError):pub.statistics(values)
        for destination in (self.study/'display.json',self.audit):
            with self.assertRaises(ValueError):pub.save(self.study,self.audit,destination)
        destination=self.root/'existing.json';destination.write_text('{}')
        with self.assertRaises(ValueError):pub.save(self.study,self.audit,destination)


if __name__=='__main__':unittest.main()
