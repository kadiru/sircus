"""Publish audited remaining-target search outcomes, without changing the planner."""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import time

from .approach_comparison_publish import require
from .benchmark_verify import contained, digest, read, sha
from .board_fallback_publish import audited_report
from .nearby_transfer_publish import protect_destination
from .nearby_four_plan import captured
from .sweep_worker import atomic

VERSION = 'sircus-remaining-two-display-v1'
STUDY_VERSION = 'sircus-remaining-two-study-v1'
AUDIT_VERSION = 'sircus-remaining-two-independent-audit-v1'
CASES = tuple('postik-test-'+s for s in ('32','34'))


def integer(n): return type(n) is int and n >= 0


def compact_results(raw, preparation):
    require([c['id'] for c in raw.get('cases',[])] == list(CASES), 'Both fixed development targets required')
    require([c['id'] for c in preparation.get('cases',[])] == list(CASES), 'Frozen preparation must contain both targets')
    prepared={c['id']:c for c in preparation['cases']}
    results=[]
    for case in raw['cases']:
        xy=case['bucket_xy_m']
        require(len(xy)==2 and all(type(n) in (int,float) and math.isfinite(n) for n in xy),'Finite bucket coordinates required')
        groups={}
        for key in ('original','search','repeat'):
            g=case['results'][key]
            require(all(integer(g.get(k)) for k in ('requested','completed','released','captures','invalid_physics'))
                    and g['requested']==g['completed']==g['released']
                    and g['captures']+g['invalid_physics']<=g['completed'],'Complete accounted releases required')
            groups[key]={k:g[k] for k in ('requested','completed','released','captures','invalid_physics')}
        require(groups['original']['completed']==3 and groups['search']['completed']==case['selected']<=32
                and groups['repeat']['completed']==3*groups['search']['captures'],'Three repeats per new capture required')
        settings=[]
        for winner in case['repeated_settings']:
            req=winner['request'];values=req['values']
            require(req.get('search_family') in ('near_miss','board_placement'),'Known search family required')
            require(len(values)==5 and all(type(n) in (int,float) and math.isfinite(n) for n in values),'Five finite shot parameters required')
            require(all(type(req.get(k,0.)) in (int,float) and math.isfinite(req.get(k,0.)) for k in ('board_heading_offset_deg','board_twist_deg'))
                    and type(req.get('source_distance_m')) in (int,float) and math.isfinite(req['source_distance_m']) and req['source_distance_m']>=0,
                    'Finite orientation and source distance required')
            require(winner['repeat_completed']==3 and integer(winner['repeat_captures']) and winner['repeat_captures']<=3,'Completed repeat count required')
            settings.append(dict(candidate_id=winner['candidate_id'],values=values,
                board_heading_offset_deg=req.get('board_heading_offset_deg',0.),
                board_twist_deg=req.get('board_twist_deg',0.),
                source_bank_id=req['source_bank_id'],source_distance_m=req['source_distance_m'],
                transfer_mode=req['transfer_mode'],parameter_delta=copy.deepcopy(req['parameter_delta']),
                search_family=req['search_family'],
                repeat_completed=3,repeat_captures=winner['repeat_captures']))
        require(len(settings)==groups['search']['captures'] and len({s['candidate_id'] for s in settings})==len(settings)
                and sum(s['repeat_captures'] for s in settings)==groups['repeat']['captures'],'Every new capturing setting repeated exactly once in summary')
        candidates={c['id']:c for c in prepared[case['id']]['candidates']}
        observed=case['results']['search']['rows']
        require(len(candidates)==groups['search']['completed'] and len(observed)==len(candidates)
                and len({r['candidate_id'] for r in observed})==len(observed)
                and {r['candidate_id'] for r in observed}==set(candidates),'Search family accounting needs every distinct released setting')
        families={name:dict(settings_tested=0,initial_captures=0,confirmed_settings=0) for name in ('near_miss','board_placement')}
        for row in observed:
            family=candidates[row['candidate_id']].get('search_family')
            require(family in families,'Known search family required')
            families[family]['settings_tested']+=1
            families[family]['initial_captures']+=int(captured(row))
        for setting in settings:
            require(setting['search_family']==candidates[setting['candidate_id']]['search_family'],'Changed successful-setting family')
            families[setting['search_family']]['confirmed_settings']+=int(setting['repeat_captures']==3)
        require(sum(r.get('board_first_score',{}).get('invalid_physics') is True for r in observed)==groups['search']['invalid_physics'],'Search invalid-physics count disagrees with observed rows')
        require({s['candidate_id'] for s in settings}=={r['candidate_id'] for r in observed if captured(r)},'Repeated winners must match observed initial captures')
        require(sum(f['initial_captures'] for f in families.values())==groups['search']['captures'],'Search capture families disagree')
        confirmed=sum(s['repeat_captures']==3 for s in settings)
        require(len(case['confirmed_settings'])==confirmed,'Confirmed setting count mismatch')
        require(all(integer(case.get(k)) for k in ('proposed','checked','admitted','selected')),'Preparation counts required')
        require(case['checked']<=160 and case['selected']<=case['admitted'],'Bounded checks and admitted releases required')
        results.append(dict(id=case['id'],bucket_xy_m=xy,**{k:case[k] for k in ('proposed','checked','admitted','selected')},
                            results=groups,confirmed_settings=confirmed,settings=settings,search_families=families))
    totals=dict(positions=2,settings_tested=sum(c['selected'] for c in results),
        initial_captures=sum(c['results']['search']['captures'] for c in results),
        search_invalid_physics=sum(c['results']['search']['invalid_physics'] for c in results),
        confirmed_settings=sum(c['confirmed_settings'] for c in results),
        recovered_positions=sum(c['confirmed_settings']>0 for c in results),
        diagnostic_releases=sum(sum(g['released'] for g in c['results'].values()) for c in results))
    return results,totals


def compose(study,audit_path):
    study,audit_path=Path(study),Path(audit_path)
    raw,provenance=audited_report(study,audit_path)
    audit,spec=read(audit_path),read(study/'contract.json')
    require(raw.get('version')==STUDY_VERSION and raw.get('phase')=='completed' and raw.get('physics_substeps')==64,
            'Completed native64 remaining-two study required')
    require(audit.get('version')==AUDIT_VERSION and integer(audit.get('checks_count')) and audit['checks_count']>0,
            'Independent remaining-two audit required')
    require(spec.get('version')==STUDY_VERSION and spec.get('physics_substeps')==64
            and spec.get('fingerprint')==digest({k:v for k,v in spec.items() if k!='fingerprint'}),'Unchanged native64 contract required')
    for name,key in (('contract.json','contract_sha256'),('preparation.json','plan_sha256'),('source-bank.json','source_bank_sha256')):
        require(audit.get(key)==sha(study/name),'Audit no longer binds '+name)
        provenance[key]=sha(study/name)
    manifest=read(study/'evidence-manifest.json')
    for name,value in manifest.items():require(sha(contained(study,name))==value,'Changed evidence: '+name)
    for name in ('contract.json','preparation.json','source-bank.json','slots.json','repeat-slots.json','rows.jsonl','native-started.json'):
        require(manifest.get(name)==sha(study/name),'Unbound evidence: '+name)
    for phase in ('controls_pre','controls_post'):
        gate=raw.get('controls',{}).get(phase,{})
        require(gate.get('status')=='passed' and gate.get('board_first_passed') is True,'Both version-4 control gates must pass')
    results,totals=compact_results(raw,read(study/'preparation.json'))
    preservation=raw.get('preservation',{})
    require(preservation.get('settings')==15 and preservation.get('completed')==45
            and integer(preservation.get('captures')) and preservation['captures']<=45,'Fifteen successful settings must have 45 preservation drops')
    require(raw.get('native_releases')==totals['diagnostic_releases']+45+18<=325,'All native releases accounted including preservation and controls')
    rows=[json.loads(l) for l in (study/'rows.jsonl').read_text().splitlines() if l.strip()]
    require(len(rows)==raw['native_releases'] and len({r['id'] for r in rows})==len(rows),'Distinct complete native records required')
    provenance['manifest_sha256']=provenance.pop('evidence_manifest_sha256')
    return dict(version=VERSION,status='completed',phase='completed',audit_status='passed',cohort='development',
        physics_substeps=64,repeats_per_capture=3,live_default_changed=False,training_performed=False,
        observed_at_unix=time.time(),results=results,totals=totals,
        preservation={k:preservation[k] for k in ('settings','completed','captures')},controls=dict(passed=18,total=18),
        native_releases=len(rows),checks_count=audit['checks_count'],provenance=provenance,
        progress_text='All scheduled drops and fresh repeats completed; independent audit passed.')


def publish(study,audit,display):
    study,audit,display=map(Path,(study,audit,display))
    protect_destination(study,audit,display,read(study/'contract.json')['source_paths'])
    section=compose(study,audit)
    report=read(display);report['remaining_two']=section;atomic(display,report)
    return section


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','audit','display-report'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();s=publish(a.study,a.audit,a.display_report)
    print(json.dumps(dict(status=s['status'],totals=s['totals'])))

if __name__=='__main__':main()
