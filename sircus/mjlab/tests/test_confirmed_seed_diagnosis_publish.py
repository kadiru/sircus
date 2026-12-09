"""Prevent stale or edited diagnosis text/plots from masquerading as source evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sircus.mjlab import confirmed_seed_diagnosis_publish as pub


class DiagnosisPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.study=self.root/'study';self.study.mkdir()
        self.audit=self.root/'audit.json';self.audit.write_text('{}')
        self.assets=self.root/'assets';self.assets.mkdir()
        self.path=self.root/'diagnosis.json'
        self.rows=[];self.cases=[]
        for number in (3,25,27,28,32,34,38,43):
            identifier=f'confirmed-seed-test-{number:02d}';lost=number in (3,25,27,28,38)
            xy=[number/100,0.]
            self.rows.append(dict(id=identifier,bucket_xy_m=xy,current={'outcome':'capture' if lost else 'flight miss'},expanded={'outcome':'flight miss' if lost else 'capture'}))
            self.cases.append(dict(id=identifier,bucket_xy_m=xy,methods={m:dict(outcome=dict(capture=lost if m=='current' else not lost),replay={'ticks':[0,10],'positions_m':[[0,0,1],[0,0,.5]]}) for m in ('current','expanded')},findings=['Measured contact'],hypotheses=['Untested correction']))
        self.diagnosis=dict(status='completed',cpu_only=True,physics_substeps=64,cases=self.cases,geometry={'rim_m':.175},checks_count=50)
        self.path.write_text(json.dumps(self.diagnosis))
        self.parent=dict(results=self.rows,methods=[{'id':'current','captures':41},{'id':'expanded','captures':39}],provenance={k:'a'*64 for k in ('report_sha256','audit_sha256','contract_sha256','manifest_sha256')})
        self.patches=[patch.object(pub,'parent_display',return_value=self.parent),patch.object(pub,'recompute',return_value=copy.deepcopy(self.diagnosis))]
        self.mocks=[p.start() for p in self.patches]
    def tearDown(self):
        for p in self.patches:p.stop()
        self.temp.cleanup()
    def compose(self):return pub.compose(self.study,self.audit,self.path,self.assets)
    def test_every_saved_value_is_recomputed_including_text_and_plot_samples(self):
        for mutate in (lambda d:d['cases'][0]['findings'].append('Invented conclusion'),lambda d:d['cases'][0]['methods']['expanded']['replay']['positions_m'][1].__setitem__(2,.9),lambda d:d['cases'][0]['methods']['expanded']['outcome'].__setitem__('capture',True)):
            changed=copy.deepcopy(self.diagnosis);mutate(changed);self.path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'recomputation'):self.compose()
    def test_parent_audit_failure_is_not_hidden_by_completed_diagnosis(self):
        self.mocks[0].side_effect=ValueError('changed parent evidence')
        with self.assertRaisesRegex(ValueError,'parent evidence'):self.compose()
    def test_complete_eight_pairs_are_required_and_original_score_is_preserved(self):
        result=self.compose()
        self.assertEqual(result['parent_summary'],dict(positions=50,current_captures=41,expanded_captures=39))
        self.assertEqual(result['native_steps_added'],0)
        self.assertFalse(result['live_default_changed'])
        for mutate in (lambda d:d['cases'].pop(),lambda d:d['cases'].reverse()):
            changed=copy.deepcopy(self.diagnosis);mutate(changed)
            self.path.write_text(json.dumps(changed));self.mocks[1].return_value=changed
            with self.assertRaisesRegex(ValueError,'eight discordant'):self.compose()
    def test_new_snapshot_does_not_replace_or_edit_source(self):
        before=self.path.read_bytes();out=self.root/'display.json'
        pub.save(self.study,self.audit,self.path,self.assets,out)
        self.assertEqual(self.path.read_bytes(),before)
        with self.assertRaisesRegex(ValueError,'new display'):pub.save(self.study,self.audit,self.path,self.assets,out)
        for output in (self.study/'new.json',self.assets/'new.json'):
            with self.assertRaisesRegex(ValueError,'immutable'):pub.save(self.study,self.audit,self.path,self.assets,output)
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
