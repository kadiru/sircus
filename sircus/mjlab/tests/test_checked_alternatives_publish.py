import copy
import json
from pathlib import Path
import tempfile
import unittest
from sircus.mjlab import checked_alternatives_publish as pub


def comparison():
    results=[]
    for i,n in enumerate([1,7,12,3,9,7]):
        candidates=[]
        for k in range(n):
            successes=3 if (i,k) in [(0,0),(1,1)] else 0
            candidates.append(dict(candidate_id=f'{i}-{k}',candidate_index=k,
                physical_request_sha256=f'{i*20+k:064x}',repeats=3,captures=successes,
                invalid_physics=0,selected_by=['current','postik'] if k==0 else [],outcomes=[bool(successes)]*3))
        capturing=sum(c['captures']>0 for c in candidates)
        results.append(dict(id=f'case-{i}',bucket_xy_m=[.1+i*.1,-.2],candidate_count=n,
            capturing_settings=capturing,confirmed_settings=capturing,releases=n*3,
            captures=capturing*3,invalid_physics=0,candidates=candidates,
            diagnosis='repeatability_issue' if i==0 else 'selection_opportunity' if i==1 else 'new_configurations_needed'))
    return dict(positions=results,totals=dict(positions=6,candidates=39,capturing_settings=2,
        confirmed_settings=2,releases=117,captures=6,invalid_physics=0,positions_with_capture=2,positions_with_confirmed_capture=2))


class PublicationTest(unittest.TestCase):
    def fixture(self, root):
        def write(name,value):(root/name).write_text(json.dumps(value))
        comp=comparison()
        write('layouts.json',dict(layouts=[dict(id=r['id'],bucket_xy_m=r['bucket_xy_m']) for r in comp['positions']]))
        write('candidate-pools.json',{})
        contract=dict(version=pub.STUDY_VERSION,cohort='development',physics_substeps=64,attempts_per_candidate=3,
            test_positions=6,max_native_releases=135,training_performed=False,scoring_version='sircus-board-first-native-capture-v4')
        contract['fingerprint']=pub.digest(contract);write('contract.json',contract)
        bindings={p.name:pub.sha(p) for p in root.iterdir()}
        slots=[dict(id=f'slot-{i}') for i in range(117)]
        write('choices.json',dict(slots=slots,bindings=bindings))
        write('native-started.json',dict(bindings=dict(bindings,**{'choices.json':pub.sha(root/'choices.json')})))
        rows=[dict(id=s['id'],adapter_directory='native-current') for s in slots]
        rows.extend(dict(id=f'control-{i}',adapter_directory='native-controls') for i in range(18))
        (root/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write('evidence-manifest.json',{p.name:pub.sha(p) for p in root.iterdir()})
        report=dict(version=pub.STUDY_VERSION,status='completed',native_completed=True,comparison=comp,
            controls={phase:dict(status='passed',board_first_passed=True) for phase in ('controls_pre','controls_post')})
        write('report.json',report)
        audit=dict(version=pub.AUDIT_VERSION,status='passed',cohort='development',frozen_before_test=True,
            checks_count=100,comparison=comp)
        for key,name in [('report_sha256','report.json'),('evidence_manifest_sha256','evidence-manifest.json'),('contract_sha256','contract.json'),('choices_sha256','choices.json'),('candidate_pools_sha256','candidate-pools.json'),('native_started_sha256','native-started.json')]:audit[key]=pub.sha(root/name)
        write('audit.json',audit)
        return root/'audit.json'

    def test_recounts_alternatives_and_preserves_repeatability_distinction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);audit=self.fixture(root);result=pub.compose(root,audit)
            self.assertEqual(result['totals']['candidates'],39)
            self.assertEqual(result['totals']['captures'],6)
            self.assertEqual(result['native_releases'],135)
            self.assertEqual([r['diagnosis'] for r in result['results'][:2]],['repeatability_issue','selection_opportunity'])
            self.assertFalse(result['live_default_changed'])

    def test_pending_withholds_conclusions_even_after_native_completion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);result=pub.pending(root)
            self.assertNotIn('results',result);self.assertNotIn('totals',result)
            self.assertEqual(result['audit_status'],'pending')

    def test_rejects_stale_or_missing_evidence(self):
        for file in ('report.json','candidate-pools.json','rows.jsonl','audit.json'):
            with self.subTest(file=file),tempfile.TemporaryDirectory() as d:
                root=Path(d);audit=self.fixture(root)
                if file=='audit.json':
                    a=pub.read(audit);a['status']='pending';audit.write_text(json.dumps(a))
                else:(root/file).write_text((root/file).read_text()+' ')
                with self.assertRaises(ValueError):pub.compose(root,audit)

    def test_inconsistent_repeat_counts_or_diagnoses_are_rejected(self):
        for mutation in (lambda c:c['positions'][0].update(diagnosis='selection_opportunity'),
                         lambda c:c['positions'][0]['candidates'][0].update(outcomes=[True,False,False]),
                         lambda c:c['positions'][1]['candidates'][1].update(physical_request_sha256=c['positions'][1]['candidates'][0]['physical_request_sha256']),
                         lambda c:c['totals'].update(captures=7)):
            c=comparison();mutation(c)
            with self.assertRaises(ValueError):pub.comparison_for(dict(comparison=c))

    def test_publish_preserves_older_sections_and_media(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'study';root.mkdir();audit=self.fixture(root)
            display=Path(d)/'display.json';old=dict(videos=[dict(src='/old.mp4')],postik_ranker=dict(status='completed'))
            display.write_text(json.dumps(old));pub.publish(root,audit,display)
            actual=pub.read(display)
            self.assertEqual(actual['videos'],old['videos']);self.assertEqual(actual['postik_ranker'],old['postik_ranker'])
            with self.assertRaises(ValueError):pub.publish(root,audit,root/'display.json')


if __name__=='__main__':unittest.main()
