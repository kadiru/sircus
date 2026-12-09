import copy
import json
from pathlib import Path
import tempfile
import unittest

from sircus.mjlab.revised_interactive_publish import compose, digest, sha


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


def fixture(root):
    h='a'*64
    positions=[dict(case=f'{i:02d}',region='near' if i<5 else 'far',bucket_xy_m=[i/100,-.4]) for i in range(1,11)]
    frozen=dict(version='sircus-revised-interactive-acceptance-v1',placements=positions,source_sha256={'plan.py':h},
        physics_substeps=64,attempts_per_method_per_position=1,maximum_comparison_drops=20,
        inherited_controls={k:dict(status='passed',board_first_passed=True) for k in ['controls_pre','controls_post']},
        comparison_binding=dict(report_sha256=h,audit_sha256=h))
    save(root/'positions.json',frozen)
    rows=[];native=[]
    for p in positions:
        for m in ['hybrid','revised']:
            release=p['case']+m;captured=int(p['case'])<=8
            preview=dict(status='feasible',bucket_xy_m=p['bucket_xy_m'],planner=m,configuration={'joint':[1,2]},
                timing=dict(planning_wall_s=1),provenance={'source_lane':'current'},selection=dict(source='current',reason='preserved_baseline_unknown_prediction'))
            result=dict(status='completed',capture=captured,outcome='direct' if captured else 'flight_miss',
                bucket_xy_m=p['bucket_xy_m'],configuration=preview['configuration'],retention_s=1. if captured else 0.,
                scalar_score_audit_passed=True,scoring_version='sircus-board-first-native-capture-v4',
                provenance=dict(substeps=64,native_release_id=release,native_cache_sha256=h))
            rows.append(dict(**p,planner=m,state='completed',preview=preview,result=result,planning_s=2,drop_s=3,
                             private_path='/home/kadir/private/should-not-leak'))
            native.append(dict(native_release_id=release,independently_rescored=True,capture=captured,invalid_physics=False,
                               native_cache_sha256=h,route='direct' if captured else None,checks_count=10))
    def timing(v):return dict(samples=10,mean_s=v,median_s=v,p90_s=v,max_s=v)
    methods={m:dict(positions=10,completed=10,captures=8,releases=10,capture_rate=.8,setup_rejections=0,invalid_physics=0,
        flight_misses=2,failed=0,planning=timing(2),backend_request=timing(1),drop=timing(3)) for m in ['hybrid','revised']}
    paired=dict(both=8,current_only=0,revised_only=0,neither=2)
    report=dict(version=frozen['version'],status='completed',audit_status='passed',positions_sha256=sha((root/'positions.json').read_bytes()),
        results=rows,progress=dict(completed=20,planned=20),comparison=methods,paired=paired,scope='HTTP integration; no new training.')
    receipt=dict(version='sircus-revised-interactive-independent-audit-v1',status='passed',positions_sha256=report['positions_sha256'],
        results_sha256=digest(rows),source_sha256=digest(frozen['source_sha256']),native=native,checks_count=200,
        actual_comparison_drops=20,maximum_comparison_drops=20,comparison=methods,paired=paired)
    return report,frozen,receipt


def bind(root,report,frozen,receipt):
    save(root/'positions.json',frozen);report['positions_sha256']=receipt['positions_sha256']=sha((root/'positions.json').read_bytes())
    receipt['results_sha256']=digest(report['results']);save(root/'audit.json',receipt)
    report['audit_sha256']=sha((root/'audit.json').read_bytes());save(root/'report.json',report)


class PublisherTest(unittest.TestCase):
    def test_audited_counts_times_and_privacy(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);report,frozen,audit=fixture(root);bind(root,report,frozen,audit)
            view=compose(root,root/'audit.json')
            self.assertEqual(view['methods']['revised']['captures'],8)
            self.assertEqual(view['controls_new'],0);self.assertEqual(view['controls_inherited'],18)
            self.assertEqual(view['native_releases'],20);self.assertEqual(view['methods']['revised']['planning']['mean_s'],2)
            self.assertNotIn('/home/',json.dumps(view));self.assertNotIn('configuration',json.dumps(view))

    def test_retention_allows_only_floating_point_roundoff(self):
        for retention,passes in [(1-2e-16,True),(1-1e-6,False)]:
            with self.subTest(retention=retention),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);report,frozen,audit=fixture(root);report['results'][0]['result']['retention_s']=retention;bind(root,report,frozen,audit)
                if passes:self.assertEqual(compose(root,root/'audit.json')['native_releases'],20)
                else:
                    with self.assertRaisesRegex(ValueError,'one continuous second'):compose(root,root/'audit.json')

    def test_refuses_changed_audit_or_result_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);report,frozen,audit=fixture(root);bind(root,report,frozen,audit)
            report['results'][0]['planning_s']=1;save(root/'report.json',report)
            with self.assertRaisesRegex(ValueError,'HTTP results changed'):compose(root,root/'audit.json')

    def test_refuses_inconsistent_or_wrong_protocol_even_if_hashes_refreshed(self):
        edits=[lambda r,f,a:r['comparison']['revised'].update(captures=9),
               lambda r,f,a:r['results'][0].update(bucket_xy_m=[.7,.2]),
               lambda r,f,a:r['results'][0]['result']['configuration'].update(joint=[5]),
               lambda r,f,a:f.update(physics_substeps=128),
               lambda r,f,a:a['native'][0].update(capture=False),
               lambda r,f,a:r['results'][0]['preview']['provenance'].update(source_lane='expanded'),
               lambda r,f,a:r['results'][0].update(state='failed')]
        for edit in edits:
            with self.subTest(edit=edit),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);r,f,a=fixture(root)
                # Break shared fixture aliases before intentional mutations.
                r,f,a=copy.deepcopy(r),copy.deepcopy(f),copy.deepcopy(a)
                r['results'][0]['result']['configuration']=copy.deepcopy(r['results'][0]['result']['configuration'])
                edit(r,f,a);bind(root,r,f,a)
                with self.assertRaises(ValueError):compose(root,root/'audit.json')

if __name__=='__main__':unittest.main()
