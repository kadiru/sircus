import copy
import json
from pathlib import Path
import tempfile
import unittest
from sircus.mjlab.placement_aim_publish import compact_results, compose, publish, CASES, STUDY_VERSION, AUDIT_VERSION
from sircus.mjlab.benchmark_verify import digest, sha


def sample():
    cases=[]; prepared=[]
    for i,name in enumerate(CASES):
        captures=int(i==0)
        request=dict(id='shot-1',values=[.4,-.2,.3,30.,.4],source_bank_id='teacher-1',source_distance_m=.1,
                     search_family='lateral_aim',transfer_mode='retain',board_heading_offset_deg=2.,
                     parameter_delta=dict(height_m=0.,tilt_deg=0.,gap_m=0.,heading_deg=2.))
        candidates=[request,dict(request,id='shot-2',search_family='height_aim')]
        def group(n,c):return dict(requested=n,completed=n,released=n,captures=c,invalid_physics=0)
        search=group(2,captures)
        search['rows']=[dict(candidate_id=c['id'],native_release=True,invalid_physics=False,
            board_first_score=dict(scoring_version='sircus-board-first-native-capture-v4',invalid_physics=False,
                                   route_success=bool(captures and j==0))) for j,c in enumerate(candidates)]
        winners=[dict(candidate_id='shot-1',request=request,repeat_captures=3,repeat_completed=3)] if captures else []
        cases.append(dict(id=name,bucket_xy_m=[1.098201,-.103146],proposed=100,checked=40,admitted=8,selected=2,
            results=dict(original=group(3,0),search=search,repeat=group(3*captures,3*captures)),
            repeated_settings=winners,confirmed_settings=winners))
        prepared.append(dict(id=name,candidates=candidates))
    return dict(cases=cases),dict(cases=prepared)


class PublishTest(unittest.TestCase):
    def test_counts_discovery_fresh_repeats_and_search_families_separately(self):
        results,totals=compact_results(*sample())
        self.assertEqual(totals,dict(positions=1,settings_tested=2,initial_captures=1,search_invalid_physics=0,confirmed_settings=1,
                                    recovered_positions=1,diagnostic_releases=8))
        self.assertEqual(results[0]['search_families']['lateral_aim'],dict(settings_tested=1,initial_captures=1,confirmed_settings=1))
        self.assertEqual(results[0]['search_families']['height_aim']['initial_captures'],0)
        self.assertEqual(results[0]['settings'][0]['repeat_captures'],3)
        self.assertNotIn('request',results[0]['settings'][0])

    def test_partial_or_inconsistent_confirmation_cannot_publish(self):
        for mutate in (
            lambda d:d['cases'][0]['results']['repeat'].update(completed=2),
            lambda d:d['cases'][0].update(repeated_settings=[]),
            lambda d:d['cases'][0]['repeated_settings'][0].update(repeat_captures=2),
            lambda d:d['cases'][0].update(confirmed_settings=[]),
            lambda d:d['cases'][0].update(id='another-target'),
            lambda d:d['cases'][0].update(checked=257),
            lambda d:d['cases'][0]['results']['search'].update(invalid_physics=1),
            lambda d:d['cases'][0]['results']['repeat'].update(invalid_physics=1),
            lambda d:d['cases'][0]['repeated_settings'][0]['request'].update(board_heading_offset_deg=float('nan')),
            lambda d:d['cases'][0]['repeated_settings'][0]['request'].update(source_distance_m=-1),
            lambda d:d['cases'][0]['results']['search']['rows'][0].update(candidate_id='shot-2'),
            lambda d:d['cases'][0]['results']['search']['rows'][0]['board_first_score'].update(route_success=False),
        ):
            d,p=sample();mutate(d)
            with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)

    def test_changed_or_unknown_family_cannot_publish(self):
        d,p=sample();p['cases'][0]['candidates']=copy.deepcopy(p['cases'][0]['candidates'])
        p['cases'][0]['candidates'][0]['search_family']='height_aim'
        with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)
        d,p=sample();p['cases'][0]['candidates'][0]['search_family']='another-family'
        with self.assertRaises((ValueError,RuntimeError)):compact_results(d,p)

    def test_invalid_simulation_stays_in_drop_denominator_without_becoming_capture(self):
        d,p=sample();case=d['cases'][0]
        case['results']['search']['invalid_physics']=1
        case['results']['search']['rows'][1]['board_first_score']['invalid_physics']=True
        result,totals=compact_results(d,p)
        self.assertEqual(result[0]['results']['search']['released'],2)
        self.assertEqual(result[0]['results']['search']['captures'],1)
        self.assertEqual(totals['settings_tested'],2)
        self.assertEqual(totals['search_invalid_physics'],1)
        self.assertEqual(totals['initial_captures'],1)

    def test_failed_confirmation_is_not_a_recovered_position(self):
        d,p=sample();c=d['cases'][0];c['results']['repeat']['captures']=0
        c['repeated_settings'][0]['repeat_captures']=0;c['confirmed_settings']=[]
        _,totals=compact_results(d,p)
        self.assertEqual(totals['initial_captures'],1)
        self.assertEqual(totals['recovered_positions'],0)


def fixture(root):
    """Synthetic publication fixture, never simulation evidence."""
    study=root/'study';study.mkdir()
    report,preparation=sample()
    spec=dict(version=STUDY_VERSION,physics_substeps=64,source_paths={})
    spec['fingerprint']=digest(spec)
    report.update(version=STUDY_VERSION,status='completed',phase='completed',physics_substeps=64,
        controls={name:dict(status='passed',board_first_passed=True) for name in ('controls_pre','controls_post')},
        preservation=dict(settings=16,completed=48,captures=48),native_releases=74)
    def write(name,value): (study/name).write_text(json.dumps(value))
    write('report.json',report)
    for name,value in [('contract.json',spec),('preparation.json',preparation),('source-bank.json',{}),
                       ('slots.json',[]),('repeat-slots.json',[]),('native-started.json',{})]:write(name,value)
    (study/'rows.jsonl').write_text(''.join(json.dumps(dict(id=f'synthetic-{i}'))+'\n' for i in range(74)))
    names=('contract.json','preparation.json','source-bank.json','slots.json','repeat-slots.json','rows.jsonl','native-started.json')
    write('evidence-manifest.json',{name:sha(study/name) for name in names})
    audit=root/'audit.json';audit.write_text(json.dumps(dict(version=AUDIT_VERSION,status='passed',checks_count=10,
        report_sha256=sha(study/'report.json'),evidence_manifest_sha256=sha(study/'evidence-manifest.json'),
        contract_sha256=sha(study/'contract.json'),plan_sha256=sha(study/'preparation.json'),source_bank_sha256=sha(study/'source-bank.json'))))
    return study,audit


class PublicationBoundaryTest(unittest.TestCase):
    def test_publish_preserves_all_existing_reports_and_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);study,audit=fixture(root);display=root/'display.json'
            existing=dict(remaining_two=dict(sentinel='old report'),video_assets=[f'movie-{i}' for i in range(17)])
            display.write_text(json.dumps(existing));result=publish(study,audit,display)
            actual=json.loads(display.read_text())
            self.assertEqual({key:actual[key] for key in existing},existing)
            self.assertEqual(actual['placement_aim'],result)
            self.assertEqual(result['preservation'],dict(settings=16,completed=48,captures=48))
            self.assertEqual(result['native_releases'],74)
            self.assertEqual(result['provenance']['report_sha256'],sha(study/'report.json'))

    def test_pending_or_changed_evidence_cannot_publish(self):
        for filename,key,value in [('audit.json','status','pending'),('audit.json','version','another-audit'),
                                   ('report.json','status','running'),('source-bank.json','changed',True)]:
            with self.subTest(filename=filename,key=key),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);study,audit=fixture(root)
                path=audit if filename=='audit.json' else study/filename
                data=json.loads(path.read_text());data[key]=value;path.write_text(json.dumps(data))
                with self.assertRaises((ValueError,RuntimeError)):compose(study,audit)

    def test_display_cannot_overwrite_evidence_or_receipt_even_via_temporary_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);study,audit=fixture(root)
            for destination in [study/'report.json',audit]:
                with self.assertRaises(ValueError):publish(study,audit,destination)
            destination=root/'display.json';destination.write_text('{}')
            destination.with_suffix('.json.tmp').symlink_to(study/'rows.jsonl')
            with self.assertRaises(ValueError):publish(study,audit,destination)

if __name__=='__main__':unittest.main()
