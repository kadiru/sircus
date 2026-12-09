"""Compose a verified, read-only UI explanation of the saved eight changed pairs.

Recompute the diagnosis from authenticated native evidence on CPU before display.
No simulation, training, live-planner change or historical result replacement.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
from .benchmark_verify import digest, read, sha
from .confirmed_seed_publish import compose as parent_display

VERSION = 'sircus-confirmed-seed-diagnosis-display-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def recompute(study, audit, assets):
    from .confirmed_seed_diagnosis import diagnose
    return diagnose(study, audit, assets)


def compose(study, audit, diagnosis, assets):
    study, audit, diagnosis, assets = map(Path, (study, audit, diagnosis, assets))
    parent = parent_display(study, audit)
    saved = read(diagnosis)
    require(saved.get('status') == 'completed' and saved.get('cpu_only') is True
            and saved.get('physics_substeps') == 64, 'Completed CPU diagnosis required')
    # This compares all numerical measurements, sample identities and text to a
    # new derivation from the unchanged source, not merely a claimed audit flag.
    verified = recompute(study, audit, assets)
    require(digest(saved) == digest(verified), 'Saved diagnosis differs from authenticated recomputation')
    by_id = {row['id']:row for row in parent['results']}
    wanted = [row['id'] for row in parent['results']
              if (row['current']['outcome']=='capture') != (row['expanded']['outcome']=='capture')]
    require(len(wanted) == 8 and [case['id'] for case in saved['cases']] == wanted,
            'Exactly the eight discordant pairs, in source order, are required')
    for case in saved['cases']:
        row=by_id[case['id']]
        require(case['bucket_xy_m']==row['bucket_xy_m'], 'Target differs from parent')
        require(set(case['methods'])=={'current','expanded'}, 'Both saved attempts required')
        for method in ('current','expanded'):
            require(case['methods'][method]['outcome']['capture'] is (row[method]['outcome']=='capture'),
                    'Paired outcome differs from audited comparison')
    counts={method['id']:method['captures'] for method in parent['methods']}
    require(counts=={'current':41,'expanded':39}, 'Expected unchanged 41 versus 39 comparison')
    cases=copy.deepcopy(saved['cases'])
    for case in cases:
        for shot in case['methods'].values():
            events=shot.get('measured_events',[])
            first={}
            for event in events:
                first.setdefault(event['channel'],event)
            shot['measured_event_count']=len(events)
            shot['measured_events']=sorted(list(first.values())+[e for e in events if e['channel']=='board' and e is not first['board']],key=lambda e:e['start_s'])
            shot['measured_events_scope']='All board intervals and first recorded interval per other contact category; full intervals remain in the authenticated diagnosis.'
    losses=[case for case in cases if case.get('change')=='expanded_lost']
    added=sum(case['methods']['expanded'].get('selection',{}).get('added_setting') is True for case in cases)
    untested=sum(case.get('selection_comparison',{}).get('checked_by_expanded') is False for case in losses)
    selection_summary=(
        'All eight changed outcomes used an added setting. At all five lost positions, '
        'the expanded planner stopped before checking the current planner’s successful candidate. '
        'The added settings helped three positions, but the choice and stopping rules also displaced five successful shots. '
        'Next proposed test: preserve a checked baseline candidate before selecting a replacement; '
        'the benefit of that change has not yet been tested.'
        if added==8 and len(losses)==5 and untested==5 else '')
    # Only derived scene measurements enter the polled display. Host paths and
    # the full evidence inventory remain in the private local diagnosis.
    return dict(version=VERSION,status='completed',audit_status='passed',physics_substeps=64,
        cpu_only=True,native_steps_added=0,training_performed=False,live_default_changed=False,
        parent_summary=dict(positions=50,current_captures=counts['current'],expanded_captures=counts['expanded']),
        cases=cases,geometry=copy.deepcopy(saved['geometry']),selection_summary=selection_summary,
        checks_count=saved['checks_count'],provenance=dict(
            report_sha256=parent['provenance']['report_sha256'],audit_sha256=parent['provenance']['audit_sha256'],
            diagnosis_sha256=sha(diagnosis),contract_sha256=parent['provenance']['contract_sha256'],
            manifest_sha256=parent['provenance']['manifest_sha256'],
            diagnostic_source_sha256=sha(Path(__file__).with_name('confirmed_seed_diagnosis.py'))),
        scope='Saved native64 flights, not new drops. Arms held at checked endpoints. '
              'Measured contacts and inferred link identity remain distinct; multiple settings changed together. '
              'Later table, robot and other rebounds are permitted after board-first rebound. '
              'No new training, planner promotion or GPU use.')


def save(study, audit, diagnosis, assets, output):
    study,audit,diagnosis,assets,output=map(Path,(study,audit,diagnosis,assets,output))
    require(not output.exists() and not output.is_symlink(), 'Use a new display snapshot')
    require(not output.resolve().is_relative_to(study.resolve())
            and not output.resolve().is_relative_to(assets.resolve())
            and output.resolve() not in (audit.resolve(),diagnosis.resolve()), 'Output overlaps immutable source')
    result=compose(study,audit,diagnosis,assets)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(status=result['status'],cases=len(result['cases']),output_sha256=sha(output))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','diagnosis','assets','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        parser.error("Set CUDA_VISIBLE_DEVICES='' for read-only CPU verification")
    print(json.dumps(save(args.study,args.audit,args.diagnosis,args.assets,args.output)))


if __name__=='__main__':main()
