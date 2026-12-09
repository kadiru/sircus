"""Final UI counts require complete frozen choices and native repeat evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from sircus.mjlab import uncertain_flight_publish as pub
HAVE_TORCH = importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    from sircus.mjlab.uncertain_flight_study import slots_for_selections,summarize
from sircus.mjlab.benchmark_verify import digest,sha


@unittest.skipUnless(HAVE_TORCH, "Existing native study imports require PyTorch; covered in pinned Ubuntu environment")
class PublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.study=self.root/'study';self.study.mkdir();self.audit=self.root/'audit.json'
        self.layouts=[];self.selections=[]
        for i,identity in enumerate(pub.IDS):
            role='loss' if identity in pub.LOSSES else 'gained_control'
            xy=[.2+i*.1,-.4];prior='expanded' if identity.endswith('34') else 'current';chosen='expanded' if identity.endswith(('34','43')) else 'current'
            self.layouts.append(dict(id=identity,bucket_xy_m=xy,diagnostic_role=role))
            originals={m:dict(id=identity+'-'+m,context_id=identity,bucket_xy_m=xy,values=[.5,.1,.3,28,.26],method=m,
                             board_heading_offset_deg=0.,board_twist_deg=0.,selected_q10=[0]*6,selected_q14=[i]*6,native_prepared=True) for m in ('current','expanded')}
            predictions={m:dict(old_forecast={'score_m':.01},score_m=.02 if m==chosen else -.1,modeled_board_contacts=1 if m=='current' else 2,
                                supported=True,uncertainty=[],predicted_route='direct') for m in ('current','expanded')}
            self.selections.append(dict(id=identity,bucket_xy_m=xy,role=role,originals=originals,
                previous_selection=dict(selected=prior,request=copy.deepcopy(originals[prior]),reason='Previous frozen choice.',predictions=copy.deepcopy(predictions)),
                selection=dict(selected=chosen,request=copy.deepcopy(originals[chosen]),reason='Keep baseline unless better predicted margin.',predictions=predictions)))
        self.slots=slots_for_selections(self.layouts,self.selections)
        self.rows=[]
        for slot in self.slots:
            source=slot['source_method'];capture=(source=='current')==(slot['context_id'] in pub.LOSSES)
            self.rows.append(dict(id=slot['id'],adapter_directory='native-'+source,native_release=True,board_first_scalar_audit_passed=True,
                native_initial_ball_center_m=[.5,.1,.5975],board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',
                route_success=capture,invalid_physics=False,whole_ball_entry=capture,max_retention_s=1.01 if capture else 0.,route_class='direct' if capture else 'not_captured')))
        for i in range(18):self.rows.append(dict(id='control-'+str(i),adapter_directory='native-controls',native_release=True,board_first_scalar_audit_passed=True,
                                              board_first_score=dict(invalid_physics=False)))
        self.write('layouts.json',dict(layouts=self.layouts));self.write('selection.json',self.selections)
        self.write('choices.json',dict(slots=self.slots,bindings={}))
        self.preceding=self.root/'preceding';self.preceding.mkdir();self.preceding_audit=self.root/'preceding-audit.json'
        self.preceding_comparison=dict(methods={'corrected':dict(positions=8,releases=24,captures=18,confirmed_positions=6)})
        (self.preceding/'report.json').write_text(json.dumps(dict(version='sircus-board-recontact-study-v1',status='completed',comparison=self.preceding_comparison)))
        (self.preceding/'evidence-manifest.json').write_text('{}');(self.preceding/'contract.json').write_text('{}')
        self.preceding_audit.write_text(json.dumps(dict(status='passed',comparison=self.preceding_comparison,report_sha256=sha(self.preceding/'report.json'),evidence_manifest_sha256=sha(self.preceding/'evidence-manifest.json'))))
        preceding_binding=dict(study=str(self.preceding),audit=str(self.preceding_audit),report_sha256=sha(self.preceding/'report.json'),audit_sha256=sha(self.preceding_audit),manifest_sha256=sha(self.preceding/'evidence-manifest.json'),contract_sha256=sha(self.preceding/'contract.json'))
        self.contract=dict(preceding_parent=preceding_binding,version=pub.STUDY_VERSION,physics_substeps=64,training_performed=False,live_default_changed=False,test_positions=8,
            attempts_per_method_per_position=3,matched_controls=18,max_native_releases=90,methods=list(pub.METHODS),frozen_inputs={})
        self.contract['fingerprint']=digest(self.contract);self.write('contract.json',self.contract)
        self.write('native-started.json',{'frozen':True});self.write_rows()
        self.comparison=summarize(self.layouts,self.slots,self.rows)
        self.report=dict(version=pub.STUDY_VERSION,status='completed',phase='completed',native_completed=True,physics_substeps=64,
            comparison=self.comparison,controls={key:dict(status='passed',board_first_passed=True) for key in ('controls_pre','controls_post')})
        self.write('report.json',self.report)
        self.receipt=dict(version=pub.AUDIT_VERSION,status='passed',checks_count=500,frozen_before_test=True,comparison=copy.deepcopy(self.comparison))
        self.seal()

    def tearDown(self):self.tmp.cleanup()
    def write(self,name,value):(self.study/name).write_text(json.dumps(value))
    def write_rows(self):(self.study/'rows.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.rows))
    def seal(self):
        self.write('evidence-manifest.json',{p.name:sha(p) for p in self.study.iterdir() if p.name not in ('report.json','evidence-manifest.json')})
        for key,name in {'report_sha256':'report.json','evidence_manifest_sha256':'evidence-manifest.json','contract_sha256':'contract.json',
                         'choices_sha256':'choices.json','selection_sha256':'selection.json','native_started_sha256':'native-started.json'}.items():self.receipt[key]=sha(self.study/name)
        self.audit.write_text(json.dumps(self.receipt))

    def test_compact_audited_results_preserve_parent_score_and_commands(self):
        result=pub.compose(self.study,self.audit)
        self.assertEqual(result['native_releases'],90);self.assertEqual(result['controls_passed'],18)
        self.assertEqual(result['parent_summary'],dict(positions=50,current_captures=41,expanded_captures=39))
        self.assertEqual([sum(c['methods'][m]['captures'] for c in result['cases']) for m in pub.METHODS],[18,9,21])
        self.assertEqual(sum(c['selection']['chosen_source']=='current' for c in result['cases']),6)
        for c in result['cases']:
            chosen=c['selection']['chosen_source']
            self.assertEqual(c['methods']['revised']['command_sha256'],c['source_commands'][chosen])
            self.assertEqual(c['methods']['previous']['command_sha256'],c['source_commands'][c['previous_selection']['chosen_source']])
        self.assertNotIn(str(self.root),json.dumps(result));self.assertNotIn('selected_q10',json.dumps(result))
        output=self.root/'display.json';saved=pub.save(self.study,self.audit,output)
        self.assertEqual(saved['output_sha256'],sha(output));self.assertEqual(json.loads(output.read_text()),result)

    def test_preceding_study_is_bound_and_unchanged(self):
        result=pub.compose(self.study,self.audit)
        self.assertEqual(result['preceding_summary'],dict(positions=8,releases=24,captures=18,confirmed_positions=6))
        for path in (self.preceding/'report.json',self.preceding/'contract.json',self.preceding/'evidence-manifest.json',self.preceding_audit):
            old=path.read_bytes();path.write_bytes(old+b' ')
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
            path.write_bytes(old)

    def test_changed_evidence_and_pending_audit_cannot_publish(self):
        for name in ('selection.json','choices.json','rows.jsonl','contract.json'):
            p=self.study/name;old=p.read_bytes();p.write_bytes(old+b' ')
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
            p.write_bytes(old)
        for key,value in [('status','pending'),('frozen_before_test',False),('checks_count',0),('selection_sha256','0'*64)]:
            changed=dict(self.receipt,**{key:value});self.audit.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
        self.audit.write_text(json.dumps(self.receipt))

    def test_missing_release_and_false_capture_fail_even_with_updated_manifest(self):
        old=copy.deepcopy(self.rows)
        self.rows.pop();self.write_rows();self.seal()
        with self.assertRaises(ValueError):pub.compose(self.study,self.audit)
        self.rows=copy.deepcopy(old);self.rows[0]['board_first_score']['max_retention_s']=.5;self.write_rows();self.seal()
        with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_replacement_command_and_selection_outcome_accounting_are_bound(self):
        self.selections[0]['selection']['request']['values'][2]+=.1
        self.write('selection.json',self.selections);self.seal()
        with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_retention_allows_binary_roundoff_but_not_a_short_capture(self):
        # A pre-scored one-second interval can subtract to 0.9999999999999998.
        # This display tolerance must not accept a genuinely shorter interval.
        for retained, accepted in ((1.-2e-16,True),(1.-1e-6,False)):
            self.rows[0]['board_first_score']['max_retention_s']=retained
            self.write_rows();self.seal()
            if accepted:
                result=pub.compose(self.study,self.audit)
                self.assertEqual(result['cases'][0]['methods']['previous']['captures'],3)
            else:
                with self.assertRaises(ValueError):pub.compose(self.study,self.audit)

    def test_original_evidence_and_existing_snapshots_cannot_be_overwritten(self):
        for output in (self.study/'new.json',self.audit,self.preceding/'new.json',self.preceding_audit):
            with self.assertRaises(ValueError):pub.save(self.study,self.audit,output)
        output=self.root/'existing.json';output.write_text('{}')
        with self.assertRaises(ValueError):pub.save(self.study,self.audit,output)


if __name__=='__main__':unittest.main()
