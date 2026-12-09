"""Compose an audit-bound display of targeted uncertain-flight selection repeats.

Only compact derived results leave the immutable study. This module does not
simulate, retrain, change a planner, or overwrite the existing live display.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
from pathlib import Path

from .benchmark_verify import contained, digest, read, sha
from .board_fallback_publish import audited_report

VERSION = 'sircus-uncertain-flight-display-v1'
STUDY_VERSION = 'sircus-uncertain-flight-study-v1'
AUDIT_VERSION = 'sircus-uncertain-flight-independent-audit-v1'
METHODS = ('previous', 'expanded', 'revised')
IDS = tuple('confirmed-seed-test-'+n for n in ('03','25','27','28','32','34','38','43'))
LOSSES = frozenset('confirmed-seed-test-'+n for n in ('03','25','27','28','38'))
ROUTES = ('direct','table_assisted','robot_assisted','mixed_assisted','other_assisted')
# Native and independent scalar scoring already require continuous one-second
# retention. Allow only binary floating-point rounding when displaying that proof.
RETENTION_ROUNDOFF_S = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def vector(value, n):
    return isinstance(value,list) and len(value)==n and all(map(finite,value))


def prediction(raw):
    """Only pre-release forecast values; never insert an observed outcome."""
    old=raw.get('old_forecast',{}).get('score_m')
    new=raw.get('score_m')
    require(all(v is None or finite(v) for v in (old,new)), 'Finite or absent predicted margins required')
    count=raw.get('modeled_board_contacts')
    require(type(count) is int and count>=0 and type(raw.get('supported')) is bool,
            'Explicit modeled-contact count and forecast support required')
    uncertainty=raw.get('uncertainty')
    require(isinstance(uncertainty,list) and all(isinstance(s,str) for s in uncertainty),
            'Explicit forecast uncertainty required')
    require(raw.get('predicted_route') in (None,'direct','table'), 'Known forecast route required')
    return dict(old_score_m=old,new_score_m=new,modeled_board_contacts=count,
                supported=raw['supported'],uncertainty=copy.deepcopy(uncertainty),route=raw.get('predicted_route'))


def settings(request, records):
    values=request.get('values')
    require(vector(values,5) and values[4]>0, 'Five finite shot settings and a positive drop gap required')
    heading=request.get('board_heading_offset_deg',0.)
    twist=request.get('board_twist_deg',0.)
    require(finite(heading) and finite(twist), 'Finite board heading and twist required')
    release=records[0].get('native_initial_ball_center_m')
    require(vector(release,3) and all(row.get('native_initial_ball_center_m')==release for row in records),
            'Matched repeats must retain the exact recorded release center')
    return dict(board_center_m=copy.deepcopy(values[:3]),release_ball_center_m=copy.deepcopy(release),
                tilt_deg=values[3],drop_gap_m=values[4],heading_offset_deg=heading,twist_deg=twist)


def compose(study, audit_path):
    from .uncertain_flight_study import summarize, slots_for_selections, physical_request
    study,audit_path=map(Path,(study,audit_path))
    raw,provenance=audited_report(study,audit_path)
    audit,spec=read(audit_path),read(study/'contract.json')
    require(raw.get('version')==STUDY_VERSION and raw.get('phase')=='completed'
            and raw.get('physics_substeps')==64 and raw.get('native_completed') is True,
            'Complete targeted native64 study required')
    require(audit.get('version')==AUDIT_VERSION and type(audit.get('checks_count')) is int
            and audit['checks_count']>0 and audit.get('frozen_before_test') is True,
            'Passed independent audit binding frozen selection required')
    require(spec.get('version')==STUDY_VERSION and spec.get('fingerprint')==digest({k:v for k,v in spec.items() if k!='fingerprint'})
            and spec.get('physics_substeps')==64 and spec.get('training_performed') is False
            and spec.get('live_default_changed') is False and spec.get('test_positions')==8
            and spec.get('attempts_per_method_per_position')==3 and spec.get('matched_controls')==18
            and spec.get('max_native_releases')==90 and spec.get('methods')==list(METHODS),
            'Unchanged targeted-repeat contract required')
    preceding=spec.get('preceding_parent',{})
    require(all(isinstance(preceding.get(k),str) for k in ('study','audit')), 'Bound preceding correction study required')
    preceding_root,preceding_audit=Path(preceding['study']),Path(preceding['audit'])
    for key,path in (('report_sha256',preceding_root/'report.json'),('audit_sha256',preceding_audit),
                     ('manifest_sha256',preceding_root/'evidence-manifest.json'),('contract_sha256',preceding_root/'contract.json')):
        require(preceding.get(key)==sha(path),'Changed preceding correction evidence: '+key)
    preceding_raw,_=audited_report(preceding_root,preceding_audit)
    preceding_receipt=read(preceding_audit)
    require(preceding_raw.get('version')=='sircus-board-recontact-study-v1'
            and preceding_raw.get('comparison')==preceding_receipt.get('comparison'),
            'Preceding correction comparison must retain its independent audit')
    old=preceding_raw['comparison']['methods']['corrected']
    preceding_summary={k:old[k] for k in ('positions','releases','captures','confirmed_positions')}
    require(preceding_summary==dict(positions=8,releases=24,captures=18,confirmed_positions=6),
            'Expected preceding eight-position correction baseline required')
    manifest=read(study/'evidence-manifest.json')
    for name,checksum in manifest.items():
        require(sha(contained(study,name))==checksum,'Changed evidence: '+name)
    required=('contract.json','selection.json','layouts.json','choices.json','native-started.json','rows.jsonl')
    for name in required:
        require(manifest.get(name)==sha(study/name),'Unbound evidence: '+name)
    for key,name in (('contract_sha256','contract.json'),('selection_sha256','selection.json'),
                     ('choices_sha256','choices.json'),('native_started_sha256','native-started.json')):
        require(audit.get(key)==sha(study/name),'Audit no longer binds '+name)
    for name,checksum in spec.get('frozen_inputs',{}).items():
        require(manifest.get(name)==checksum,'Frozen input differs from final manifest: '+name)
    for phase in ('controls_pre','controls_post'):
        gate=raw.get('controls',{}).get(phase,{})
        require(gate.get('status')=='passed' and gate.get('board_first_passed') is True,
                'Both independent native control gates must pass')
    layouts=read(study/'layouts.json')['layouts']
    selections=read(study/'selection.json')
    choices=read(study/'choices.json')
    slots=choices['slots']
    require([row['id'] for row in layouts]==list(IDS) and [row['id'] for row in selections]==list(IDS),
            'Exactly the eight diagnosed development positions required')
    require(slots==slots_for_selections(layouts,selections),'Frozen slots changed from selected exact commands')
    rows=[json.loads(line) for line in (study/'rows.jsonl').read_text().splitlines() if line.strip()]
    require(len(rows)==90 and len({r['id'] for r in rows})==90,'Exactly 90 distinct native releases required')
    by_id={row['id']:row for row in rows}
    controls=[r for r in rows if r['adapter_directory']=='native-controls']
    require(len(controls)==18 and all(r.get('native_release') is True
            and r.get('board_first_scalar_audit_passed') is True
            and r['board_first_score']['invalid_physics'] is False for r in controls),
            'All 18 controls need native releases and independent valid scores')
    comparison=summarize(layouts,slots,rows)
    require(raw.get('comparison')==comparison and audit.get('comparison')==comparison,
            'Report and audit comparison disagree with observed repeat rows')
    cases=[]
    for layout,selection in zip(layouts,selections,strict=True):
        identity=layout['id']
        role='loss' if identity in LOSSES else 'gained_control'
        require(layout.get('diagnostic_role')==role and selection.get('role')==role
                and selection.get('bucket_xy_m')==layout['bucket_xy_m'] and vector(layout['bucket_xy_m'],2),
                'Development groups and target coordinates must remain unchanged')
        decision=selection['selection'];chosen=decision.get('selected')
        previous=selection['previous_selection'];prior=previous.get('selected')
        require(prior in ('current','expanded') and isinstance(previous.get('reason'),str)
                and previous.get('request')==selection['originals'][prior],
                'Previous selection must retain its exact checked source command')
        require(chosen in ('current','expanded') and isinstance(decision.get('reason'),str)
                and decision.get('request')==selection['originals'][chosen],
                'Correction must select an exact checked source command')
        source_commands={m:digest(physical_request(selection['originals'][m])) for m in ('current','expanded')}
        case=dict(id=identity,bucket_xy_m=copy.deepcopy(layout['bucket_xy_m']),role=role,methods={},
            source_commands=source_commands,
            previous_selection=dict(chosen_source=prior,reason=previous['reason']),
            selection=dict(chosen_source=chosen,reason=decision['reason'],
                predictions={m:prediction(decision['predictions'][m]) for m in ('current','expanded')}))
        for method in METHODS:
            source={'previous':prior,'expanded':'expanded','revised':chosen}[method]
            request=selection['originals'][source]
            own=sorted([s for s in slots if s['context_id']==identity and s['method']==method],key=lambda s:s['repeat_index'])
            require(len(own)==3 and [s['repeat_index'] for s in own]==[0,1,2], 'Three distinct repeats required')
            recorded=[by_id[s['id']] for s in own]
            command_hash=digest(physical_request(request))
            for slot,row in zip(own,recorded,strict=True):
                require(slot['source_method']==source and slot['source_request_sha256']==digest(request)
                        and digest(physical_request(slot['request']))==command_hash,
                        'Repeat command changed from checked source')
                score=row['board_first_score']
                require(row.get('native_release') is True and row.get('board_first_scalar_audit_passed') is True
                        and score.get('scoring_version')=='sircus-board-first-native-capture-v4'
                        and type(score.get('route_success')) is bool and type(score.get('invalid_physics')) is bool,
                        'Independently scored native64 repeat required')
                if score['route_success']:
                    require(not score['invalid_physics'] and score.get('whole_ball_entry') is True
                            and finite(score.get('max_retention_s')) and score['max_retention_s']>=1.-RETENTION_ROUNDOFF_S
                            and score.get('route_class') in ROUTES, 'Capture needs valid whole-ball one-second retention')
            scores=[r['board_first_score'] for r in recorded]
            case['methods'][method]=dict(source_method=source,attempts=3,captures=sum(s['route_success'] for s in scores),
                invalid_physics=sum(s['invalid_physics'] for s in scores),
                outcomes=[s['route_success'] for s in scores],routes=[s['route_class'] if s['route_success'] else None for s in scores],
                command_sha256=command_hash,settings=settings(request,recorded),release_ids=[s['id'] for s in own])
        for method in METHODS:
            own=case['methods'][method]
            require(own['command_sha256']==source_commands[own['source_method']],
                    'Comparison command differs from its checked original')
            for other in METHODS:
                peer=case['methods'][other]
                require(own['source_method']!=peer['source_method'] or own['settings']==peer['settings'],
                        'Same checked source has different recorded settings across methods')
        cases.append(case)
    provenance.update(contract_sha256=sha(study/'contract.json'),selection_sha256=sha(study/'selection.json'),
                      manifest_sha256=provenance.pop('evidence_manifest_sha256'))
    return dict(version=VERSION,status='completed',audit_status='passed',physics_substeps=64,
        positions=8,repeats_per_choice=3,native_releases=90,controls_passed=18,frozen_before_test=True,
        training_performed=False,live_default_changed=False,checks_count=audit['checks_count'],
        parent_summary=dict(positions=50,current_captures=41,expanded_captures=39),
        preceding_summary=preceding_summary,cases=cases,provenance=provenance)


def save(study, audit, output):
    study,audit,output=map(Path,(study,audit,output))
    require(not output.exists() and not output.is_symlink(),'Use a fresh display snapshot')
    spec=read(study/'contract.json')
    roots=[study.resolve()]
    receipts={audit.resolve()}
    for key in ('source_parent','parent','preceding_parent'):
        binding=spec.get(key,{})
        if isinstance(binding.get('study'),str):roots.append(Path(binding['study']).resolve())
        if isinstance(binding.get('audit'),str):receipts.add(Path(binding['audit']).resolve())
    require(not any(output.resolve().is_relative_to(root) for root in roots) and output.resolve() not in receipts,
            'Output cannot replace original or parent evidence')
    result=compose(study,audit)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(status=result['status'],cases=len(result['cases']),output_sha256=sha(output))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':parser.error("Set CUDA_VISIBLE_DEVICES='' for CPU-only publication")
    print(json.dumps(save(args.study,args.audit,args.output)))


if __name__=='__main__':main()
