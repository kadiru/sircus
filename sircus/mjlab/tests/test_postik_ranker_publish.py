import json
from pathlib import Path
import tempfile
import unittest
from sircus.mjlab import postik_ranker_publish as pub


class PublicationTest(unittest.TestCase):
    def fixture(self, root):
        def write(name,value):
            (root/name).write_text(json.dumps(value))
        layouts,slots,selections,rows=[],[],[],[]
        for i in range(50):
            identity=f'case-{i}'
            layouts.append(dict(id=identity,bucket_xy_m=[i*.01,-.3]))
            selections.append(dict(context_id=identity,setup_shared=True,extra_setup_checks=0,
                selection_uses_native_outcomes=False,candidates=[] if i==49 else [{},{}],candidate_count=0 if i==49 else 2,
                current_source_candidate_id=None if i==49 else 'a',selected_source_candidate_id=None if i==49 else 'b',
                timing=dict(shared_current_request_s=10.,rerank_s=.01,postik_shared_request_s=10.01)))
            for method in pub.METHODS:
                name=identity+'-'+method
                slots.append(dict(id=name,context_id=identity,method=method,request=None if i==49 else {}))
                if i!=49:
                    rows.append(dict(id=name,adapter_directory='native-current',native_release=True,
                        board_first_scalar_audit_passed=True,board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',
                        route_success=i<(35 if method=='current' else 40),invalid_physics=False)))
        rows.extend(dict(id=f'control-{i}',adapter_directory='native-controls') for i in range(18))
        write('layouts.json',dict(layouts=layouts));write('plans.json',[]);write('selection.json',selections)
        write('postik-checkpoint.json',{});write('postik-fit.json',{})
        write('postik-training-manifest.json',dict(dataset_verification=dict(retained_settings=1000)))
        contract=dict(methods=list(pub.METHODS),test_positions=50,physics_substeps=64,
            attempts_per_method_per_position=1,training_performed=True,scoring_version='sircus-board-first-native-capture-v4')
        contract['fingerprint']=pub.digest(contract);write('contract.json',contract)
        bindings={p.name:pub.sha(p) for p in root.iterdir()}
        write('choices.json',dict(slots=slots,bindings=bindings))
        write('native-started.json',dict(bindings=dict(bindings,**{'choices.json':pub.sha(root/'choices.json')})))
        (root/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write('evidence-manifest.json',{p.name:pub.sha(p) for p in root.iterdir()})
        methods={m:dict(captures=n,releases=49,setup_rejections=1,flight_misses=49-n,invalid_physics=0) for m,n in [('current',35),('postik',40)]}
        report=dict(version=pub.STUDY_VERSION,status='completed',native_completed=True,comparison=dict(methods=methods),
            controls={phase:dict(status='passed',board_first_passed=True) for phase in ('controls_pre','controls_post')})
        write('report.json',report)
        audit=dict(version=pub.AUDIT_VERSION,status='passed',frozen_before_test=True,checks_count=100,comparison=report['comparison'])
        for key,name in [('report_sha256','report.json'),('evidence_manifest_sha256','evidence-manifest.json'),('contract_sha256','contract.json'),('choices_sha256','choices.json'),('native_started_sha256','native-started.json')]:audit[key]=pub.sha(root/name)
        write('audit.json',audit)
        return root/'audit.json'

    def test_recomputes_counts_and_distinguishes_shared_time(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);audit=self.fixture(root);result=pub.compose(root,audit)
            self.assertEqual([m['captures'] for m in result['methods']],[35,40])
            self.assertEqual(result['timing']['shared_current_request_s']['mean'],10.)
            self.assertAlmostEqual(result['timing']['rerank_s']['mean'],.01)
            self.assertEqual(result['results'][-1]['candidate_count'],0)
            self.assertTrue(result['same_candidate_pool'])
            self.assertNotIn('request_s',result['methods'][1])

    def test_pending_never_exposes_results_even_if_native_finished(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);result=pub.pending(root)
            self.assertEqual(result['audit_status'],'pending')
            self.assertNotIn('methods',result);self.assertNotIn('results',result)

    def test_rejects_failed_or_stale_audit_and_changed_evidence(self):
        for mutation in ('pending','report','checkpoint'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as d:
                root=Path(d);audit=self.fixture(root)
                if mutation=='pending':
                    value=pub.read(audit);value['status']='pending';audit.write_text(json.dumps(value))
                elif mutation=='report':(root/'report.json').write_text((root/'report.json').read_text()+' ')
                else:(root/'postik-checkpoint.json').write_text('{"changed":true}')
                with self.assertRaises(ValueError):pub.compose(root,audit)

    def test_successful_controls_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);audit=self.fixture(root)
            report=pub.read(root/'report.json');report['controls']['controls_post']['board_first_passed']=False
            (root/'report.json').write_text(json.dumps(report))
            a=pub.read(audit);a['report_sha256']=pub.sha(root/'report.json');audit.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,'control blocks'):pub.compose(root,audit)


if __name__=='__main__':unittest.main()
